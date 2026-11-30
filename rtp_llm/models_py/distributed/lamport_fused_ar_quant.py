from __future__ import annotations

import fcntl
import glob
import hashlib
import logging
import os
import site
import sys
import threading
import weakref
from typing import Any, Dict, Optional, Tuple

import torch
import torch.distributed as dist
from torch import nn

_MAX_DECODE_ROWS = 128
_MAX_HIDDEN = 8192
_ACTIVE_TP_SIZE = 0
_EXT: Any = None
_EXT_LOCK = threading.Lock()

_RMS_NORM_CLS: Any = None
_COLLECTIVE_TORCH_CACHE: Any = None
_TP_GROUP_INFO_CACHE: Dict[int, Tuple[Any, int, int]] = {}


def _is_sm90_device(device: Optional[torch.device] = None) -> bool:
    try:
        if not torch.cuda.is_available() or torch.version.hip is not None:
            return False
        if device is not None and getattr(device, "type", None) != "cuda":
            return False
        target = device if device is not None else torch.cuda.current_device()
        return torch.cuda.get_device_capability(target) == (9, 0)
    except Exception:
        return False


def lamport_fused_ar_norm_quant_enabled(
    device: Optional[torch.device] = None,
) -> bool:
    return _is_sm90_device(device)


def _get_rms_norm_cls():
    global _RMS_NORM_CLS
    if _RMS_NORM_CLS is None:
        from rtp_llm.models_py.modules.base.cuda.norm import RMSResNorm

        _RMS_NORM_CLS = RMSResNorm
    return _RMS_NORM_CLS


def _resolve_tp_group():
    global _COLLECTIVE_TORCH_CACHE
    ct = _COLLECTIVE_TORCH_CACHE
    if ct is None:
        from rtp_llm.models_py.distributed import collective_torch

        ct = collective_torch
        _COLLECTIVE_TORCH_CACHE = ct
    if getattr(ct, "_initialized", False):
        return ct._get_group(ct.Group.TP)
    return dist.group.WORLD


def _resolve_tp_group_info() -> Tuple[Any, int, int]:
    tp_group = _resolve_tp_group()
    gid = id(tp_group)
    cached = _TP_GROUP_INFO_CACHE.get(gid)
    if cached is not None and cached[0]() is tp_group:
        return tp_group, cached[1], cached[2]
    tp_size = dist.get_world_size(tp_group)
    tp_rank = dist.get_group_rank(tp_group, dist.get_rank())
    try:
        _TP_GROUP_INFO_CACHE[gid] = (weakref.ref(tp_group), tp_size, tp_rank)
    except TypeError:
        pass
    return tp_group, tp_size, tp_rank


_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <vector>
#include <tuple>
#include <optional>
#include <cstdint>

at::Tensor lamport_create_handle(int64_t tp_rank, int64_t tp_size, int64_t device_id,
                                 int64_t max_tokens, int64_t max_hidden);
bool lamport_connect_peers(const at::Tensor& all_pkts_cpu, int64_t tp_rank,
                           int64_t tp_size, int64_t device_id);
void lamport_destroy();
bool lamport_is_ready();
int64_t lamport_tp_size();
int64_t lamport_sm_count();
std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor>
lamport_fused_ar_res_norm_quant_op(
    const at::Tensor& hidden_states,
    const std::optional<at::Tensor>& residual,
    const at::Tensor& weight,
    double eps,
    bool return_bf16,
    bool scale_ue8m0,
    bool plus_one,
    int64_t cluster_mode,
    bool use_pdl);
"""


_CUDA_SOURCE = r"""
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/Float8_e4m3fn.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <tuple>

namespace {

constexpr int kMaxTp = 8;
constexpr int kNumBufs = 3;
constexpr int kMaxDecodeRows = 128;
constexpr int kMaxHidden = 8192;
constexpr int kFastH = 5120;

struct LamportHandlePacket {
    cudaIpcMemHandle_t ipc_handle;
    uintptr_t raw_ptr;
    size_t slot_stride_bytes;
    uint64_t instance_id;
    uint64_t boot_hash;
    pid_t pid;
    int device_id;
    int tp_rank;
    int tp_size;
};

struct LamportState {
    uint8_t* local_ws{nullptr};
    int32_t* local_ctrl{nullptr};  // [0]=flag, [1]=clear_i4 (8B int2), [16]=counter
    std::array<uint8_t*, kMaxTp> peer_ws{};
    std::array<bool, kMaxTp> peer_opened_ipc{};
    size_t slot_stride_bytes{0};
    int device_id{-1};
    int tp_rank{-1};
    int tp_size{0};
    int sm_count{1};
    int sm_major{0};
    int max_tokens{0};
    int max_hidden{0};
    bool connected{false};
};

struct LamportLaunchArgs {
    uint8_t* peer_ws[kMaxTp];
    int32_t* ctrl;
    size_t slot_stride_bytes;
    int my_rank;
};

std::mutex g_mu;
std::shared_ptr<LamportState> g_pending;
std::shared_ptr<LamportState> g_active;
std::atomic<const LamportState*> g_fast{nullptr};

void cleanup_locked(std::shared_ptr<LamportState>& st) {
    if (!st) {
        return;
    }
    int prev_dev = -1;
    (void)cudaGetDevice(&prev_dev);
    if (st->device_id >= 0) {
        (void)cudaSetDevice(st->device_id);
    }
    for (int r = 0; r < kMaxTp; ++r) {
        if (st->peer_opened_ipc[r] && st->peer_ws[r] != nullptr) {
            (void)cudaIpcCloseMemHandle(st->peer_ws[r]);
            st->peer_ws[r] = nullptr;
            st->peer_opened_ipc[r] = false;
        }
    }
    if (st->local_ws != nullptr) {
        (void)cudaFree(st->local_ws);
        st->local_ws = nullptr;
    }
    if (st->local_ctrl != nullptr) {
        (void)cudaFree(st->local_ctrl);
        st->local_ctrl = nullptr;
    }
    if (prev_dev >= 0 && prev_dev != st->device_id) {
        (void)cudaSetDevice(prev_dev);
    }
    st.reset();
}

const LamportState* ready_state() {
    const LamportState* s = g_fast.load(std::memory_order_acquire);
    return (s != nullptr && s->connected) ? s : nullptr;
}

__global__ void fill_neg_zero_u32_kernel(uint32_t* dst, size_t count_u32) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < count_u32; i += stride) {
        dst[i] = 0x80008000u;
    }
}

__device__ __forceinline__ int2 ld_cg_i2(const int32_t* ptr) {
    int2 ret;
    asm volatile("ld.global.cg.v2.s32 {%0, %1}, [%2];"
                 : "=r"(ret.x), "=r"(ret.y)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int4 ld_global_nc_i4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.nc.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int4 ld_global_i4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.global.v4.s32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ int4 ld_volatile_i4(const int4* ptr) {
    int4 ret;
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(ret.x), "=r"(ret.y), "=r"(ret.z), "=r"(ret.w)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ void st_global_i4(int4* ptr, const int4& v) {
    asm volatile("st.global.v4.s32 [%0], {%1, %2, %3, %4};"
                 ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void st_global_cg_i4(int4* ptr, const int4& v) {
    asm volatile("st.global.cg.v4.s32 [%0], {%1, %2, %3, %4};"
                 ::"l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ void st_global_i2(int2* ptr, const int2& v) {
    asm volatile("st.global.v2.s32 [%0], {%1, %2};"
                 ::"l"(ptr), "r"(v.x), "r"(v.y));
}

__device__ __forceinline__ uint2 ld_global_nc_u2(const uint2* ptr) {
    uint2 ret;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];"
                 : "=r"(ret.x), "=r"(ret.y)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ uint2 ld_global_u2(const uint2* ptr) {
    uint2 ret;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];"
                 : "=r"(ret.x), "=r"(ret.y)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ uint2 ld_volatile_u2(const uint2* ptr) {
    uint2 ret;
    asm volatile("ld.volatile.global.v2.u32 {%0, %1}, [%2];"
                 : "=r"(ret.x), "=r"(ret.y)
                 : "l"(ptr));
    return ret;
}

__device__ __forceinline__ void st_global_u2(uint2* ptr, const uint2& v) {
    asm volatile("st.global.v2.u32 [%0], {%1, %2};"
                 ::"l"(ptr), "r"(v.x), "r"(v.y));
}

__device__ __forceinline__ void st_global_cg_i2_val(int32_t* ptr, int a, int b) {
    asm volatile("st.global.cg.v2.s32 [%0], {%1, %2};" ::"l"(ptr), "r"(a), "r"(b));
}

__device__ __forceinline__ void st_global_cg_s32(int32_t* ptr, int v) {
    asm volatile("st.global.cg.s32 [%0], %1;" ::"l"(ptr), "r"(v));
}

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__device__ __forceinline__ uint32_t remove_neg_zero_u32(uint32_t u) {
    const uint32_t m = u ^ 0x80008000u;
    const uint32_t low15 = m & 0x7FFF7FFFu;
    const uint32_t is_nz = ~((low15 + 0x7FFF7FFFu) | m) & 0x80008000u;
    return u ^ is_nz;
}

__device__ __forceinline__ int4 remove_neg_zero_i4(int4 v) {
    v.x = static_cast<int>(remove_neg_zero_u32(static_cast<uint32_t>(v.x)));
    v.y = static_cast<int>(remove_neg_zero_u32(static_cast<uint32_t>(v.y)));
    v.z = static_cast<int>(remove_neg_zero_u32(static_cast<uint32_t>(v.z)));
    v.w = static_cast<int>(remove_neg_zero_u32(static_cast<uint32_t>(v.w)));
    return v;
}

__device__ __forceinline__ uint2 remove_neg_zero_u2(uint2 v) {
    v.x = remove_neg_zero_u32(v.x);
    v.y = remove_neg_zero_u32(v.y);
    return v;
}

__device__ __forceinline__ bool has_neg_zero_i4(const int4& v) {
    const uint32_t z0 = static_cast<uint32_t>(v.x) ^ 0x80008000u;
    const uint32_t z1 = static_cast<uint32_t>(v.y) ^ 0x80008000u;
    const uint32_t z2 = static_cast<uint32_t>(v.z) ^ 0x80008000u;
    const uint32_t z3 = static_cast<uint32_t>(v.w) ^ 0x80008000u;
    const uint32_t any = (((z0 - 0x00010001u) & ~z0)
                        | ((z1 - 0x00010001u) & ~z1)
                        | ((z2 - 0x00010001u) & ~z2)
                        | ((z3 - 0x00010001u) & ~z3))
                       & 0x80008000u;
    return any != 0u;
}

__device__ __forceinline__ bool has_neg_zero_u2(const uint2& v) {
    const uint32_t z0 = v.x ^ 0x80008000u;
    const uint32_t z1 = v.y ^ 0x80008000u;
    const uint32_t any = (((z0 - 0x00010001u) & ~z0)
                        | ((z1 - 0x00010001u) & ~z1))
                       & 0x80008000u;
    return any != 0u;
}

template <int N>
__device__ __forceinline__ float GroupReduceSum(float val) {
    constexpr unsigned mask = 0xffffffffu;
    if constexpr (N >= 32) val += __shfl_xor_sync(mask, val, 16);
    if constexpr (N >= 16) val += __shfl_xor_sync(mask, val, 8);
    if constexpr (N >= 8)  val += __shfl_xor_sync(mask, val, 4);
    if constexpr (N >= 4)  val += __shfl_xor_sync(mask, val, 2);
    if constexpr (N >= 2)  val += __shfl_xor_sync(mask, val, 1);
    return val;
}

template <int N>
__device__ __forceinline__ float GroupReduceMax(float val) {
    constexpr unsigned mask = 0xffffffffu;
    if constexpr (N >= 32) val = fmaxf(val, __shfl_xor_sync(mask, val, 16));
    if constexpr (N >= 16) val = fmaxf(val, __shfl_xor_sync(mask, val, 8));
    if constexpr (N >= 8)  val = fmaxf(val, __shfl_xor_sync(mask, val, 4));
    if constexpr (N >= 4)  val = fmaxf(val, __shfl_xor_sync(mask, val, 2));
    if constexpr (N >= 2)  val = fmaxf(val, __shfl_xor_sync(mask, val, 1));
    return val;
}

__device__ __forceinline__ float2 fmul2_rn(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return __fmul2_rn(a, b);
#else
    return make_float2(a.x * b.x, a.y * b.y);
#endif
}

template <int N>
constexpr int next_pow2() {
    if constexpr (N <= 2) return 2;
    else if constexpr (N <= 4) return 4;
    else if constexpr (N <= 8) return 8;
    else if constexpr (N <= 16) return 16;
    else return 32;
}

// Fast SM90 Lamport Fused Kernel for H == 5120 (8 elems/thread, int4):
//   SINGLE_TOKEN=true : grid = CLUSTER_SIZE * M (each cluster handles 1 token, zero loops)
//   SINGLE_TOKEN=false: grid = min(sm_count, M), CLUSTER_SIZE == 1 (1..2 tokens per CTA)
template <int BLOCK_THREADS, int CLUSTER_SIZE, int TP_SIZE, bool HAS_RESIDUAL,
          bool RETURN_BF16, bool SCALE_UE8M0, bool SINGLE_TOKEN, bool USE_PDL>
__global__ void __launch_bounds__(BLOCK_THREADS)
lamport_h5120_i4_kernel(
    const LamportLaunchArgs args,
    const __nv_bfloat16* __restrict__ hidden_states,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    c10::Float8_e4m3fn* __restrict__ output_q,
    void* __restrict__ output_s,
    __nv_bfloat16* __restrict__ output_bf16,
    const int64_t M,
    const int64_t stride_h_row,
    const int64_t stride_r_row,
    const int64_t stride_q_row,
    const int64_t stride_bf16_row,
    const int64_t aligned_M,
    const float eps,
    const float quant_eps,
    const float w_bias) {
    constexpr int kHidden = kFastH;
    constexpr int kHiddenI4 = kFastH / 8;  // 640
    constexpr float kInvK = 1.0f / static_cast<float>(kHidden);
    constexpr int kNumWarps = BLOCK_THREADS / 32;
    constexpr int kWarpPow2 = next_pow2<kNumWarps>();
    constexpr int kPeers = TP_SIZE - 1;
    static_assert(BLOCK_THREADS * CLUSTER_SIZE == kHiddenI4, "must cover 5120/8=640 i4s");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    const int cluster_cta_rank = (CLUSTER_SIZE > 1) ? static_cast<int>(cluster.block_rank()) : 0;
    const int cluster_id = (CLUSTER_SIZE > 1) ? static_cast<int>(blockIdx.x / CLUSTER_SIZE)
                                              : static_cast<int>(blockIdx.x);
    const int num_clusters = (CLUSTER_SIZE > 1) ? static_cast<int>(gridDim.x / CLUSTER_SIZE)
                                                : static_cast<int>(gridDim.x);
#else
    const int cluster_cta_rank = 0;
    const int cluster_id = static_cast<int>(blockIdx.x);
    const int num_clusters = static_cast<int>(gridDim.x);
#endif

    const int warp_idx = static_cast<int>(threadIdx.x >> 5);
    const int lane_in_warp = static_cast<int>(threadIdx.x & 31);
    const int half_warp = lane_in_warp >> 4;
    const int lane16 = lane_in_warp & 15;
    const int local_group = warp_idx * 2 + half_warp;
    const int global_group = cluster_cta_rank * (BLOCK_THREADS / 16) + local_group;
    const int tid_in_token = cluster_cta_rank * BLOCK_THREADS + static_cast<int>(threadIdx.x);
    const int col_off = tid_in_token * 8;

    // Prefetch constant RMS weight immediately (independent of upstream GEMM).
    const int4 w_i4 = ld_global_nc_i4(reinterpret_cast<const int4*>(weight + col_off));
    __nv_bfloat162 w_bf2[4];
    std::memcpy(w_bf2, &w_i4, sizeof(w_bf2));

    if constexpr (USE_PDL) {
        pdl_wait();
    }

    const int2 ctrl_meta = ld_cg_i2(args.ctrl);
    const int flag_val = ctrl_meta.x;
    const int clear_i4_cnt = ctrl_meta.y;

    const size_t flag_off = static_cast<size_t>(flag_val) * args.slot_stride_bytes;
    const size_t clear_off = static_cast<size_t>((flag_val + 2) % 3) * args.slot_stride_bytes;
    const int my_rank = args.my_rank;

    if constexpr (SINGLE_TOKEN) {
        const int64_t r = static_cast<int64_t>(cluster_id);
        const int64_t h_i4_off = r * kHiddenI4 + tid_in_token;
        const int64_t tot_i4 = M * kHiddenI4;

        int4 local_h = ld_global_nc_i4(
            reinterpret_cast<const int4*>(hidden_states + r * stride_h_row + col_off));
        local_h = remove_neg_zero_i4(local_h);

        if constexpr (kPeers > 0) {
#pragma unroll
            for (int k = 1; k < TP_SIZE; ++k) {
                const int dst = (my_rank + k) % TP_SIZE;
                const int send_slot = (my_rank < dst) ? my_rank : (my_rank - 1);
                int4* dst_ptr = reinterpret_cast<int4*>(args.peer_ws[dst] + flag_off)
                                + (static_cast<int64_t>(send_slot) * tot_i4 + h_i4_off);
                st_global_i4(dst_ptr, local_h);
            }

            if (clear_i4_cnt > 0) {
                const int4 nz_i4 = make_int4(
                    static_cast<int>(0x80008000u), static_cast<int>(0x80008000u),
                    static_cast<int>(0x80008000u), static_cast<int>(0x80008000u));
                int4* clr_ptr = reinterpret_cast<int4*>(args.peer_ws[my_rank] + clear_off);
                const int flat_tid = static_cast<int>(blockIdx.x) * BLOCK_THREADS + static_cast<int>(threadIdx.x);
                const int flat_stride = static_cast<int>(gridDim.x) * BLOCK_THREADS;
                for (int c = flat_tid; c < clear_i4_cnt; c += flat_stride) {
                    st_global_cg_i4(clr_ptr + c, nz_i4);
                }
            }
        }

        int4* r_ptr = reinterpret_cast<int4*>(residual + r * stride_r_row + col_off);
        int4 r_i4{};
        if constexpr (HAS_RESIDUAL) {
            r_i4 = ld_global_i4(r_ptr);
        }

        float2 acc[4];
        {
            __nv_bfloat162 l_bf2[4];
            std::memcpy(l_bf2, &local_h, sizeof(l_bf2));
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                acc[p] = __bfloat1622float2(l_bf2[p]);
            }
        }

        if constexpr (kPeers > 0) {
            const int4* local_in_base = reinterpret_cast<const int4*>(args.peer_ws[my_rank] + flag_off);
            int4 peer_vals[kPeers > 0 ? kPeers : 1];
            uint32_t done_mask = 0u;
            constexpr uint32_t kAllDone = (1u << kPeers) - 1u;
            while (done_mask != kAllDone) {
#pragma unroll
                for (int s = 0; s < kPeers; ++s) {
                    if ((done_mask & (1u << s)) == 0u) {
                        const int4 pv = ld_volatile_i4(
                            local_in_base + (static_cast<int64_t>(s) * tot_i4 + h_i4_off));
                        if (!has_neg_zero_i4(pv)) {
                            peer_vals[s] = pv;
                            done_mask |= (1u << s);
                        }
                    }
                }
            }
#pragma unroll
            for (int s = 0; s < kPeers; ++s) {
                __nv_bfloat162 p_bf2[4];
                std::memcpy(p_bf2, &peer_vals[s], sizeof(p_bf2));
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 pf = __bfloat1622float2(p_bf2[p]);
                    acc[p].x += pf.x;
                    acc[p].y += pf.y;
                }
            }
        }

        float2 res_f2[4];
        float s0 = 0.0f;
        float s1 = 0.0f;
        __nv_bfloat162 res_bf2[4];
        if constexpr (HAS_RESIDUAL) {
            __nv_bfloat162 r_bf2[4];
            std::memcpy(r_bf2, &r_i4, sizeof(r_bf2));
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 rf = __bfloat1622float2(r_bf2[p]);
                const float rx = acc[p].x + rf.x;
                const float ry = acc[p].y + rf.y;
                res_f2[p] = make_float2(rx, ry);
                res_bf2[p] = __float22bfloat162_rn(res_f2[p]);
                s0 = fmaf(rx, rx, s0);
                s1 = fmaf(ry, ry, s1);
            }
        } else {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                res_f2[p] = acc[p];
                res_bf2[p] = __float22bfloat162_rn(res_f2[p]);
                s0 = fmaf(res_f2[p].x, res_f2[p].x, s0);
                s1 = fmaf(res_f2[p].y, res_f2[p].y, s1);
            }
        }
        int4 out_r_i4;
        std::memcpy(&out_r_i4, res_bf2, sizeof(out_r_i4));
        st_global_i4(r_ptr, out_r_i4);

        const float warp_sq = GroupReduceSum<32>(s0 + s1);
        __shared__ float s_warp[kNumWarps];
        [[maybe_unused]] __shared__ float s_cta_sum;
        if (lane_in_warp == 0) {
            s_warp[warp_idx] = warp_sq;
        }
        __syncthreads();

        float total_sq;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if constexpr (CLUSTER_SIZE > 1) {
            const float block_sq = GroupReduceSum<kWarpPow2>(
                (lane_in_warp < kNumWarps) ? s_warp[lane_in_warp] : 0.0f);
            if (threadIdx.x == 0) {
                s_cta_sum = block_sq;
            }
            cluster.sync();
            float peer_sq = (lane_in_warp < CLUSTER_SIZE)
                                ? *cluster.map_shared_rank(&s_cta_sum, lane_in_warp)
                                : 0.0f;
            asm volatile("" : "+f"(peer_sq) :: "memory");
            total_sq = GroupReduceSum<CLUSTER_SIZE>(peer_sq);
            total_sq = __shfl_sync(0xffffffffu, total_sq, 0);
            asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
        } else {
            total_sq = GroupReduceSum<kWarpPow2>(
                (lane_in_warp < kNumWarps) ? s_warp[lane_in_warp] : 0.0f);
            total_sq = __shfl_sync(0xffffffffu, total_sq, 0);
        }
#else
        total_sq = GroupReduceSum<kWarpPow2>(
            (lane_in_warp < kNumWarps) ? s_warp[lane_in_warp] : 0.0f);
        total_sq = __shfl_sync(0xffffffffu, total_sq, 0);
#endif
        const float rstd = rsqrtf(fmaf(total_sq, kInvK, eps));

        __nv_bfloat162 y_bf2[4];
        float2 y_f2[4];
        float local_absmax = quant_eps;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 w2 = __bfloat1622float2(w_bf2[p]);
            const __nv_bfloat162 ybf = __float22bfloat162_rn(
                make_float2(res_f2[p].x * rstd * (w2.x + w_bias),
                            res_f2[p].y * rstd * (w2.y + w_bias)));
            y_bf2[p] = ybf;
            const float2 yf = __bfloat1622float2(ybf);
            y_f2[p] = yf;
            local_absmax = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
        }

        if constexpr (RETURN_BF16) {
            int4 out_bf16_i4;
            std::memcpy(&out_bf16_i4, y_bf2, sizeof(out_bf16_i4));
            st_global_i4(reinterpret_cast<int4*>(output_bf16 + r * stride_bf16_row + col_off), out_bf16_i4);
        }

        local_absmax = GroupReduceMax<16>(local_absmax);
        float y_scale;
        if constexpr (SCALE_UE8M0) {
            const float s_raw = fmaxf(local_absmax * (1.0f / 448.0f), 1e-10f);
            const uint32_t s_bits = __float_as_uint(s_raw);
            uint32_t exp_biased = ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u);
            exp_biased = exp_biased < 254u ? exp_biased : 254u;
            y_scale = __uint_as_float((254u - exp_biased) << 23);
            if (lane16 == 0) {
                const int scale_col = global_group >> 2;
                const int byte_idx = global_group & 3;
                reinterpret_cast<uint8_t*>(
                    static_cast<uint32_t*>(output_s) + static_cast<int64_t>(scale_col) * aligned_M + r)[byte_idx]
                    = static_cast<uint8_t>(exp_biased);
            }
        } else {
            const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
            y_scale = 1.0f / s_inv;
            if (lane16 == 0) {
                static_cast<float*>(output_s)[static_cast<int64_t>(global_group) * aligned_M + r] = s_inv;
            }
        }

        __nv_fp8x2_storage_t out_fp8x2[4];
        const float2 y_scale_2 = {y_scale, y_scale};
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 q2 = fmul2_rn(y_f2[p], y_scale_2);
            q2.x = fminf(fmaxf(q2.x, -448.0f), 448.0f);
            q2.y = fminf(fmaxf(q2.y, -448.0f), 448.0f);
            out_fp8x2[p] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
        }
        int2 out_i2;
        std::memcpy(&out_i2, out_fp8x2, sizeof(out_i2));
        st_global_i2(reinterpret_cast<int2*>(output_q + r * stride_q_row + col_off), out_i2);

        if (threadIdx.x == 0) {
            const int prev = atomicAdd(args.ctrl + 16, 1);
            if (prev == static_cast<int>(gridDim.x) - 1) {
                const int next_flag = (flag_val == 2) ? 0 : (flag_val + 1);
                const int next_clear = static_cast<int>(tot_i4) * kPeers;
                st_global_cg_i2_val(args.ctrl, next_flag, next_clear);
                st_global_cg_s32(args.ctrl + 16, 0);
            }
        }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        if constexpr (CLUSTER_SIZE > 1) {
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        }
#endif
        if constexpr (USE_PDL) {
            pdl_trigger();
        }
        return;
    } else {
        // MULTI_TOKEN path: M <= 128 and grid <= 78 => at most 2 tokens per CTA (CLUSTER_SIZE == 1).
        constexpr int kMaxTokensPerCta = 2;
        const int64_t tot_i4 = M * kHiddenI4;
        int4 local_hs[kMaxTokensPerCta];
        int tok_cnt = 0;
        for (int64_t r = cluster_id; r < M && tok_cnt < kMaxTokensPerCta; r += num_clusters) {
            int4 lh = ld_global_nc_i4(
                reinterpret_cast<const int4*>(hidden_states + r * stride_h_row + col_off));
            lh = remove_neg_zero_i4(lh);
            local_hs[tok_cnt] = lh;
            if constexpr (kPeers > 0) {
                const int64_t h_i4_off = r * kHiddenI4 + tid_in_token;
#pragma unroll
                for (int k = 1; k < TP_SIZE; ++k) {
                    const int dst = (my_rank + k) % TP_SIZE;
                    const int send_slot = (my_rank < dst) ? my_rank : (my_rank - 1);
                    int4* dst_ptr = reinterpret_cast<int4*>(args.peer_ws[dst] + flag_off)
                                    + (static_cast<int64_t>(send_slot) * tot_i4 + h_i4_off);
                    st_global_i4(dst_ptr, lh);
                }
            }
            ++tok_cnt;
        }

        if constexpr (kPeers > 0) {
            if (clear_i4_cnt > 0) {
                const int4 nz_i4 = make_int4(
                    static_cast<int>(0x80008000u), static_cast<int>(0x80008000u),
                    static_cast<int>(0x80008000u), static_cast<int>(0x80008000u));
                int4* clr_ptr = reinterpret_cast<int4*>(args.peer_ws[my_rank] + clear_off);
                const int flat_tid = static_cast<int>(blockIdx.x) * BLOCK_THREADS + static_cast<int>(threadIdx.x);
                const int flat_stride = static_cast<int>(gridDim.x) * BLOCK_THREADS;
                for (int c = flat_tid; c < clear_i4_cnt; c += flat_stride) {
                    st_global_cg_i4(clr_ptr + c, nz_i4);
                }
            }
        }

        __shared__ float s_warp[2][kNumWarps];
        const int4* local_in_base = reinterpret_cast<const int4*>(args.peer_ws[my_rank] + flag_off);

        for (int ti = 0; ti < tok_cnt; ++ti) {
            const int sb_idx = ti & 1;
            const int64_t r = static_cast<int64_t>(cluster_id) + static_cast<int64_t>(ti) * num_clusters;
            const int64_t h_i4_off = r * kHiddenI4 + tid_in_token;
            int4* r_ptr = reinterpret_cast<int4*>(residual + r * stride_r_row + col_off);
            int4 r_i4{};
            if constexpr (HAS_RESIDUAL) {
                r_i4 = ld_global_i4(r_ptr);
            }

            float2 acc[4];
            {
                __nv_bfloat162 l_bf2[4];
                std::memcpy(l_bf2, &local_hs[ti], sizeof(l_bf2));
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    acc[p] = __bfloat1622float2(l_bf2[p]);
                }
            }

            if constexpr (kPeers > 0) {
                int4 peer_vals[kPeers > 0 ? kPeers : 1];
                uint32_t done_mask = 0u;
                constexpr uint32_t kAllDone = (1u << kPeers) - 1u;
                while (done_mask != kAllDone) {
#pragma unroll
                    for (int s = 0; s < kPeers; ++s) {
                        if ((done_mask & (1u << s)) == 0u) {
                            const int4 pv = ld_volatile_i4(
                                local_in_base + (static_cast<int64_t>(s) * tot_i4 + h_i4_off));
                            if (!has_neg_zero_i4(pv)) {
                                peer_vals[s] = pv;
                                done_mask |= (1u << s);
                            }
                        }
                    }
                }
#pragma unroll
                for (int s = 0; s < kPeers; ++s) {
                    __nv_bfloat162 p_bf2[4];
                    std::memcpy(p_bf2, &peer_vals[s], sizeof(p_bf2));
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 pf = __bfloat1622float2(p_bf2[p]);
                        acc[p].x += pf.x;
                        acc[p].y += pf.y;
                    }
                }
            }

            float2 res_f2[4];
            float s0 = 0.0f;
            float s1 = 0.0f;
            __nv_bfloat162 res_bf2[4];
            if constexpr (HAS_RESIDUAL) {
                __nv_bfloat162 r_bf2[4];
                std::memcpy(r_bf2, &r_i4, sizeof(r_bf2));
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 rf = __bfloat1622float2(r_bf2[p]);
                    const float rx = acc[p].x + rf.x;
                    const float ry = acc[p].y + rf.y;
                    res_f2[p] = make_float2(rx, ry);
                    res_bf2[p] = __float22bfloat162_rn(res_f2[p]);
                    s0 = fmaf(rx, rx, s0);
                    s1 = fmaf(ry, ry, s1);
                }
            } else {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    res_f2[p] = acc[p];
                    res_bf2[p] = __float22bfloat162_rn(res_f2[p]);
                    s0 = fmaf(res_f2[p].x, res_f2[p].x, s0);
                    s1 = fmaf(res_f2[p].y, res_f2[p].y, s1);
                }
            }
            int4 out_r_i4;
            std::memcpy(&out_r_i4, res_bf2, sizeof(out_r_i4));
            st_global_i4(r_ptr, out_r_i4);

            const float warp_sq = GroupReduceSum<32>(s0 + s1);
            if (lane_in_warp == 0) {
                s_warp[sb_idx][warp_idx] = warp_sq;
            }
            __syncthreads();

            const float total_sq = GroupReduceSum<kWarpPow2>(
                (lane_in_warp < kNumWarps) ? s_warp[sb_idx][lane_in_warp] : 0.0f);
            const float rstd = rsqrtf(fmaf(total_sq, kInvK, eps));

            __nv_bfloat162 y_bf2[4];
            float2 y_f2[4];
            float local_absmax = quant_eps;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 w2 = __bfloat1622float2(w_bf2[p]);
                const __nv_bfloat162 ybf = __float22bfloat162_rn(
                    make_float2(res_f2[p].x * rstd * (w2.x + w_bias),
                                res_f2[p].y * rstd * (w2.y + w_bias)));
                y_bf2[p] = ybf;
                const float2 yf = __bfloat1622float2(ybf);
                y_f2[p] = yf;
                local_absmax = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
            }

            if constexpr (RETURN_BF16) {
                int4 out_bf16_i4;
                std::memcpy(&out_bf16_i4, y_bf2, sizeof(out_bf16_i4));
                st_global_i4(reinterpret_cast<int4*>(output_bf16 + r * stride_bf16_row + col_off), out_bf16_i4);
            }

            local_absmax = GroupReduceMax<16>(local_absmax);
            float y_scale;
            if constexpr (SCALE_UE8M0) {
                const float s_raw = fmaxf(local_absmax * (1.0f / 448.0f), 1e-10f);
                const uint32_t s_bits = __float_as_uint(s_raw);
                uint32_t exp_biased = ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u);
                exp_biased = exp_biased < 254u ? exp_biased : 254u;
                y_scale = __uint_as_float((254u - exp_biased) << 23);
                if (lane16 == 0) {
                    const int scale_col = global_group >> 2;
                    const int byte_idx = global_group & 3;
                    reinterpret_cast<uint8_t*>(
                        static_cast<uint32_t*>(output_s) + static_cast<int64_t>(scale_col) * aligned_M + r)[byte_idx]
                        = static_cast<uint8_t>(exp_biased);
                }
            } else {
                const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
                y_scale = 1.0f / s_inv;
                if (lane16 == 0) {
                    static_cast<float*>(output_s)[static_cast<int64_t>(global_group) * aligned_M + r] = s_inv;
                }
            }

            __nv_fp8x2_storage_t out_fp8x2[4];
            const float2 y_scale_2 = {y_scale, y_scale};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 q2 = fmul2_rn(y_f2[p], y_scale_2);
                q2.x = fminf(fmaxf(q2.x, -448.0f), 448.0f);
                q2.y = fminf(fmaxf(q2.y, -448.0f), 448.0f);
                out_fp8x2[p] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
            }
            int2 out_i2;
            std::memcpy(&out_i2, out_fp8x2, sizeof(out_i2));
            st_global_i2(reinterpret_cast<int2*>(output_q + r * stride_q_row + col_off), out_i2);

            if (ti + 1 < tok_cnt) {
                // Ensure s_warp isn't overwritten by warp 0 before other warps finished using it?
                // Actually s_warp is only read right after __syncthreads() in this same loop body,
                // so the next iteration's __syncthreads() already separates writes from reads.
            }
        }

        if (threadIdx.x == 0) {
            const int prev = atomicAdd(args.ctrl + 16, 1);
            if (prev == static_cast<int>(gridDim.x) - 1) {
                const int next_flag = (flag_val == 2) ? 0 : (flag_val + 1);
                const int next_clear = static_cast<int>(tot_i4) * kPeers;
                st_global_cg_i2_val(args.ctrl, next_flag, next_clear);
                st_global_cg_s32(args.ctrl + 16, 0);
            }
        }
        if constexpr (USE_PDL) {
            pdl_trigger();
        }
    }
}

// Templated SM90 Cluster + uint2 (4 elems/thread, 1 warp = 128-elem group) kernel:
//   (BLOCK_THREADS=160, CLUSTER_SIZE=8), (320, 4), or (640, 2)
template <int BLOCK_THREADS, int CLUSTER_SIZE, int TP_SIZE, bool HAS_RESIDUAL,
          bool RETURN_BF16, bool SCALE_UE8M0, bool USE_PDL>
__global__ void __launch_bounds__(BLOCK_THREADS)
lamport_h5120_u2_kernel(
    const LamportLaunchArgs args,
    const __nv_bfloat16* __restrict__ hidden_states,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    c10::Float8_e4m3fn* __restrict__ output_q,
    void* __restrict__ output_s,
    __nv_bfloat16* __restrict__ output_bf16,
    const int64_t M,
    const int64_t stride_h_row,
    const int64_t stride_r_row,
    const int64_t stride_q_row,
    const int64_t stride_bf16_row,
    const int64_t aligned_M,
    const float eps,
    const float quant_eps,
    const float w_bias) {
    constexpr int kHidden = kFastH;
    constexpr int kHiddenU2 = kFastH / 4;  // 1280
    constexpr int kHiddenI4 = kFastH / 8;  // 640
    constexpr float kInvK = 1.0f / static_cast<float>(kHidden);
    constexpr int kNumWarps = BLOCK_THREADS / 32;
    constexpr int kWarpPow2 = next_pow2<kNumWarps>();
    constexpr int kClusterSize = CLUSTER_SIZE;
    constexpr int kPeers = TP_SIZE - 1;
    static_assert(BLOCK_THREADS * CLUSTER_SIZE == kHiddenU2, "must cover 5120/4=1280 u2s");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cooperative_groups::cluster_group cluster = cooperative_groups::this_cluster();
    const int cluster_cta_rank = static_cast<int>(cluster.block_rank());
    const int r_id = static_cast<int>(blockIdx.x / kClusterSize);
#else
    const int cluster_cta_rank = 0;
    const int r_id = static_cast<int>(blockIdx.x);
#endif
    const int64_t r = static_cast<int64_t>(r_id);
    const int warp_idx = static_cast<int>(threadIdx.x >> 5);
    const int lane_in_warp = static_cast<int>(threadIdx.x & 31);
    const int global_group = cluster_cta_rank * kNumWarps + warp_idx;
    const int tid_in_token = cluster_cta_rank * BLOCK_THREADS + static_cast<int>(threadIdx.x);
    const int col_off = tid_in_token * 4;

    const uint2 w_u2 = ld_global_nc_u2(reinterpret_cast<const uint2*>(weight + col_off));
    __nv_bfloat162 w_bf2[2];
    std::memcpy(w_bf2, &w_u2, sizeof(w_bf2));

    if constexpr (USE_PDL) {
        pdl_wait();
    }

    const int2 ctrl_meta = ld_cg_i2(args.ctrl);
    const int flag_val = ctrl_meta.x;
    const int clear_i4_cnt = ctrl_meta.y;

    const size_t flag_off = static_cast<size_t>(flag_val) * args.slot_stride_bytes;
    const size_t clear_off = static_cast<size_t>((flag_val + 2) % 3) * args.slot_stride_bytes;
    const int my_rank = args.my_rank;

    const int64_t h_u2_off = r * kHiddenU2 + tid_in_token;
    const int64_t tot_u2 = M * kHiddenU2;
    const int64_t tot_i4 = M * kHiddenI4;

    uint2 local_h = ld_global_nc_u2(
        reinterpret_cast<const uint2*>(hidden_states + r * stride_h_row + col_off));
    local_h = remove_neg_zero_u2(local_h);

    if constexpr (kPeers > 0) {
#pragma unroll
        for (int k = 1; k < TP_SIZE; ++k) {
            const int dst = (my_rank + k) % TP_SIZE;
            const int send_slot = (my_rank < dst) ? my_rank : (my_rank - 1);
            uint2* dst_ptr = reinterpret_cast<uint2*>(args.peer_ws[dst] + flag_off)
                             + (static_cast<int64_t>(send_slot) * tot_u2 + h_u2_off);
            st_global_u2(dst_ptr, local_h);
        }

        if (clear_i4_cnt > 0) {
            const int4 nz_i4 = make_int4(
                static_cast<int>(0x80008000u), static_cast<int>(0x80008000u),
                static_cast<int>(0x80008000u), static_cast<int>(0x80008000u));
            int4* clr_ptr = reinterpret_cast<int4*>(args.peer_ws[my_rank] + clear_off);
            const int flat_tid = static_cast<int>(blockIdx.x) * BLOCK_THREADS + static_cast<int>(threadIdx.x);
            const int flat_stride = static_cast<int>(gridDim.x) * BLOCK_THREADS;
            for (int c = flat_tid; c < clear_i4_cnt; c += flat_stride) {
                st_global_cg_i4(clr_ptr + c, nz_i4);
            }
        }
    }

    uint2* r_ptr = reinterpret_cast<uint2*>(residual + r * stride_r_row + col_off);
    uint2 r_u2{};
    if constexpr (HAS_RESIDUAL) {
        r_u2 = ld_global_u2(r_ptr);
    }

    float2 acc[2];
    {
        __nv_bfloat162 l_bf2[2];
        std::memcpy(l_bf2, &local_h, sizeof(l_bf2));
        acc[0] = __bfloat1622float2(l_bf2[0]);
        acc[1] = __bfloat1622float2(l_bf2[1]);
    }

    if constexpr (kPeers > 0) {
        const uint2* local_in_base = reinterpret_cast<const uint2*>(args.peer_ws[my_rank] + flag_off);
        uint2 peer_vals[kPeers > 0 ? kPeers : 1];
        uint32_t done_mask = 0u;
        constexpr uint32_t kAllDone = (1u << kPeers) - 1u;
        while (done_mask != kAllDone) {
#pragma unroll
            for (int s = 0; s < kPeers; ++s) {
                if ((done_mask & (1u << s)) == 0u) {
                    const uint2 pv = ld_volatile_u2(
                        local_in_base + (static_cast<int64_t>(s) * tot_u2 + h_u2_off));
                    if (!has_neg_zero_u2(pv)) {
                        peer_vals[s] = pv;
                        done_mask |= (1u << s);
                    }
                }
            }
        }
#pragma unroll
        for (int s = 0; s < kPeers; ++s) {
            __nv_bfloat162 p_bf2[2];
            std::memcpy(p_bf2, &peer_vals[s], sizeof(p_bf2));
            const float2 p0 = __bfloat1622float2(p_bf2[0]);
            const float2 p1 = __bfloat1622float2(p_bf2[1]);
            acc[0].x += p0.x;
            acc[0].y += p0.y;
            acc[1].x += p1.x;
            acc[1].y += p1.y;
        }
    }

    float2 res_f2[2];
    float s0 = 0.0f;
    float s1 = 0.0f;
    __nv_bfloat162 res_bf2[2];
    if constexpr (HAS_RESIDUAL) {
        __nv_bfloat162 r_bf2[2];
        std::memcpy(r_bf2, &r_u2, sizeof(r_bf2));
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 rf = __bfloat1622float2(r_bf2[p]);
            const float rx = acc[p].x + rf.x;
            const float ry = acc[p].y + rf.y;
            res_f2[p] = make_float2(rx, ry);
            res_bf2[p] = __float22bfloat162_rn(res_f2[p]);
            s0 = fmaf(rx, rx, s0);
            s1 = fmaf(ry, ry, s1);
        }
    } else {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            res_f2[p] = acc[p];
            res_bf2[p] = __float22bfloat162_rn(res_f2[p]);
            s0 = fmaf(res_f2[p].x, res_f2[p].x, s0);
            s1 = fmaf(res_f2[p].y, res_f2[p].y, s1);
        }
    }
    uint2 out_r_u2;
    std::memcpy(&out_r_u2, res_bf2, sizeof(out_r_u2));
    st_global_u2(r_ptr, out_r_u2);

    const float warp_sq = GroupReduceSum<32>(s0 + s1);
    __shared__ float s_warp[kNumWarps];
    __shared__ float s_cta_sum;
    if (lane_in_warp == 0) {
        s_warp[warp_idx] = warp_sq;
    }
    __syncthreads();

    float total_sq = GroupReduceSum<kWarpPow2>((lane_in_warp < kNumWarps) ? s_warp[lane_in_warp] : 0.0f);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if (threadIdx.x == 0) {
        s_cta_sum = total_sq;
    }
    cluster.sync();
    float peer_sq = (lane_in_warp < kClusterSize)
                        ? *cluster.map_shared_rank(&s_cta_sum, lane_in_warp)
                        : 0.0f;
    asm volatile("" : "+f"(peer_sq) :: "memory");
    total_sq = GroupReduceSum<kClusterSize>(peer_sq);
    total_sq = __shfl_sync(0xffffffffu, total_sq, 0);
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
#endif
    const float rstd = rsqrtf(fmaf(total_sq, kInvK, eps));

    __nv_bfloat162 y_bf2[2];
    float2 y_f2[2];
    float local_absmax = quant_eps;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const float2 w2 = __bfloat1622float2(w_bf2[p]);
        const __nv_bfloat162 ybf = __float22bfloat162_rn(
            make_float2(res_f2[p].x * rstd * (w2.x + w_bias),
                        res_f2[p].y * rstd * (w2.y + w_bias)));
        y_bf2[p] = ybf;
        const float2 yf = __bfloat1622float2(ybf);
        y_f2[p] = yf;
        local_absmax = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
    }

    if constexpr (RETURN_BF16) {
        uint2 out_bf16_u2;
        std::memcpy(&out_bf16_u2, y_bf2, sizeof(out_bf16_u2));
        st_global_u2(reinterpret_cast<uint2*>(output_bf16 + r * stride_bf16_row + col_off), out_bf16_u2);
    }

    local_absmax = GroupReduceMax<32>(local_absmax);
    float y_scale;
    if constexpr (SCALE_UE8M0) {
        const float s_raw = fmaxf(local_absmax * (1.0f / 448.0f), 1e-10f);
        const uint32_t s_bits = __float_as_uint(s_raw);
        uint32_t exp_biased = ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u);
        exp_biased = exp_biased < 254u ? exp_biased : 254u;
        y_scale = __uint_as_float((254u - exp_biased) << 23);
        if (lane_in_warp == 0) {
            const int scale_col = global_group >> 2;
            const int byte_idx = global_group & 3;
            reinterpret_cast<uint8_t*>(
                static_cast<uint32_t*>(output_s) + static_cast<int64_t>(scale_col) * aligned_M + r)[byte_idx]
                = static_cast<uint8_t>(exp_biased);
        }
    } else {
        const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
        y_scale = 1.0f / s_inv;
        if (lane_in_warp == 0) {
            static_cast<float*>(output_s)[static_cast<int64_t>(global_group) * aligned_M + r] = s_inv;
        }
    }

    __nv_fp8x2_storage_t out_fp8x2[2];
    const float2 y_scale_2 = {y_scale, y_scale};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        float2 q2 = fmul2_rn(y_f2[p], y_scale_2);
        q2.x = fminf(fmaxf(q2.x, -448.0f), 448.0f);
        q2.y = fminf(fmaxf(q2.y, -448.0f), 448.0f);
        out_fp8x2[p] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
    }
    uint32_t out_u32;
    std::memcpy(&out_u32, out_fp8x2, sizeof(out_u32));
    *reinterpret_cast<uint32_t*>(output_q + r * stride_q_row + col_off) = out_u32;

    if (threadIdx.x == 0) {
        const int prev = atomicAdd(args.ctrl + 16, 1);
        if (prev == static_cast<int>(gridDim.x) - 1) {
            const int next_flag = (flag_val == 2) ? 0 : (flag_val + 1);
            const int next_clear = static_cast<int>(tot_i4) * kPeers;
            st_global_cg_i2_val(args.ctrl, next_flag, next_clear);
            st_global_cg_s32(args.ctrl + 16, 0);
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
#endif
    if constexpr (USE_PDL) {
        pdl_trigger();
    }
}

// Generic Lamport kernel for arbitrary H % 128 == 0, H <= 8192 (block = 512, 32 groups/pass, up to 2 passes).
template <int TP_SIZE, bool HAS_RESIDUAL, bool RETURN_BF16, bool SCALE_UE8M0>
__global__ void __launch_bounds__(512)
lamport_generic_i4_kernel(
    const LamportLaunchArgs args,
    const __nv_bfloat16* __restrict__ hidden_states,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    c10::Float8_e4m3fn* __restrict__ output_q,
    void* __restrict__ output_s,
    __nv_bfloat16* __restrict__ output_bf16,
    const int64_t M,
    const int H,
    const int ngroups,
    const int64_t stride_h_row,
    const int64_t stride_r_row,
    const int64_t stride_q_row,
    const int64_t stride_bf16_row,
    const int64_t aligned_M,
    const float inv_K,
    const float eps,
    const float quant_eps,
    const float w_bias) {
    constexpr int kNumWarps = 16;
    constexpr int kGroupsPerPass = 32;  // 512 / 16
    constexpr int kPeers = TP_SIZE - 1;
    const int H_i4 = H >> 3;

    const int warp_idx = static_cast<int>(threadIdx.x >> 5);
    const int lane_in_warp = static_cast<int>(threadIdx.x & 31);
    const int half_warp = lane_in_warp >> 4;
    const int lane16 = lane_in_warp & 15;
    const int base_group = warp_idx * 2 + half_warp;

    const int2 ctrl_meta = ld_cg_i2(args.ctrl);
    const int flag_val = ctrl_meta.x;
    const int clear_i4_cnt = ctrl_meta.y;

    const size_t flag_off = static_cast<size_t>(flag_val) * args.slot_stride_bytes;
    const size_t clear_off = static_cast<size_t>((flag_val + 2) % 3) * args.slot_stride_bytes;
    const int my_rank = args.my_rank;
    const int64_t tot_i4 = M * H_i4;

    int4 w_pass[2]{};
    bool valid_pass[2]{false, false};
    int col_pass[2]{0, 0};
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int g = pass * kGroupsPerPass + base_group;
        if (g < ngroups) {
            valid_pass[pass] = true;
            col_pass[pass] = g * 128 + lane16 * 8;
            w_pass[pass] = ld_global_nc_i4(reinterpret_cast<const int4*>(weight + col_pass[pass]));
        }
    }

    // Push all tokens belonging to this CTA first.
    if constexpr (kPeers > 0) {
        for (int64_t r = blockIdx.x; r < M; r += gridDim.x) {
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                if (valid_pass[pass]) {
                    const int col_off = col_pass[pass];
                    int4 lh = ld_global_nc_i4(
                        reinterpret_cast<const int4*>(hidden_states + r * stride_h_row + col_off));
                    lh = remove_neg_zero_i4(lh);
                    const int64_t h_i4_off = r * H_i4 + (col_off >> 3);
#pragma unroll
                    for (int k = 1; k < TP_SIZE; ++k) {
                        const int dst = (my_rank + k) % TP_SIZE;
                        const int send_slot = (my_rank < dst) ? my_rank : (my_rank - 1);
                        int4* dst_ptr = reinterpret_cast<int4*>(args.peer_ws[dst] + flag_off)
                                        + (static_cast<int64_t>(send_slot) * tot_i4 + h_i4_off);
                        st_global_i4(dst_ptr, lh);
                    }
                }
            }
        }
        if (clear_i4_cnt > 0) {
            const int4 nz_i4 = make_int4(
                static_cast<int>(0x80008000u), static_cast<int>(0x80008000u),
                static_cast<int>(0x80008000u), static_cast<int>(0x80008000u));
            int4* clr_ptr = reinterpret_cast<int4*>(args.peer_ws[my_rank] + clear_off);
            const int flat_tid = static_cast<int>(blockIdx.x) * 512 + static_cast<int>(threadIdx.x);
            const int flat_stride = static_cast<int>(gridDim.x) * 512;
            for (int c = flat_tid; c < clear_i4_cnt; c += flat_stride) {
                st_global_cg_i4(clr_ptr + c, nz_i4);
            }
        }
    }

    __shared__ float s_warp[2][kNumWarps];
    const int4* local_in_base = reinterpret_cast<const int4*>(args.peer_ws[my_rank] + flag_off);

    int row_iter = 0;
    for (int64_t r = blockIdx.x; r < M; r += gridDim.x, ++row_iter) {
        const int sb_idx = row_iter & 1;
        float2 res_f2[2][4];
        float s0 = 0.0f;
        float s1 = 0.0f;

#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            if (!valid_pass[pass]) continue;
            const int col_off = col_pass[pass];
            const int64_t h_i4_off = r * H_i4 + (col_off >> 3);

            int4 lh = ld_global_nc_i4(
                reinterpret_cast<const int4*>(hidden_states + r * stride_h_row + col_off));
            lh = remove_neg_zero_i4(lh);
            float2 acc[4];
            {
                __nv_bfloat162 l_bf2[4];
                std::memcpy(l_bf2, &lh, sizeof(l_bf2));
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    acc[p] = __bfloat1622float2(l_bf2[p]);
                }
            }
            if constexpr (kPeers > 0) {
                int4 peer_vals[kPeers > 0 ? kPeers : 1];
                uint32_t done_mask = 0u;
                constexpr uint32_t kAllDone = (1u << kPeers) - 1u;
                while (done_mask != kAllDone) {
#pragma unroll
                    for (int s = 0; s < kPeers; ++s) {
                        if ((done_mask & (1u << s)) == 0u) {
                            const int4 pv = ld_volatile_i4(
                                local_in_base + (static_cast<int64_t>(s) * tot_i4 + h_i4_off));
                            if (!has_neg_zero_i4(pv)) {
                                peer_vals[s] = pv;
                                done_mask |= (1u << s);
                            }
                        }
                    }
                }
#pragma unroll
                for (int s = 0; s < kPeers; ++s) {
                    __nv_bfloat162 p_bf2[4];
                    std::memcpy(p_bf2, &peer_vals[s], sizeof(p_bf2));
#pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const float2 pf = __bfloat1622float2(p_bf2[p]);
                        acc[p].x += pf.x;
                        acc[p].y += pf.y;
                    }
                }
            }

            int4* r_ptr = reinterpret_cast<int4*>(residual + r * stride_r_row + col_off);
            __nv_bfloat162 res_bf2[4];
            if constexpr (HAS_RESIDUAL) {
                const int4 r_i4 = ld_global_i4(r_ptr);
                __nv_bfloat162 r_bf2[4];
                std::memcpy(r_bf2, &r_i4, sizeof(r_bf2));
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 rf = __bfloat1622float2(r_bf2[p]);
                    const float rx = acc[p].x + rf.x;
                    const float ry = acc[p].y + rf.y;
                    res_f2[pass][p] = make_float2(rx, ry);
                    res_bf2[p] = __float22bfloat162_rn(res_f2[pass][p]);
                    s0 = fmaf(rx, rx, s0);
                    s1 = fmaf(ry, ry, s1);
                }
            } else {
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    res_f2[pass][p] = acc[p];
                    res_bf2[p] = __float22bfloat162_rn(res_f2[pass][p]);
                    s0 = fmaf(res_f2[pass][p].x, res_f2[pass][p].x, s0);
                    s1 = fmaf(res_f2[pass][p].y, res_f2[pass][p].y, s1);
                }
            }
            int4 out_r_i4;
            std::memcpy(&out_r_i4, res_bf2, sizeof(out_r_i4));
            st_global_i4(r_ptr, out_r_i4);
        }

        const float warp_sq = GroupReduceSum<32>(s0 + s1);
        if (lane_in_warp == 0) {
            s_warp[sb_idx][warp_idx] = warp_sq;
        }
        __syncthreads();
        float total_sq = GroupReduceSum<16>(
            (lane_in_warp < kNumWarps) ? s_warp[sb_idx][lane_in_warp] : 0.0f);
        total_sq = __shfl_sync(0xffffffffu, total_sq, 0);
        const float rstd = rsqrtf(fmaf(total_sq, inv_K, eps));

#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int g = pass * kGroupsPerPass + base_group;
            const int col_off = col_pass[pass];
            __nv_bfloat162 y_bf2[4];
            float2 y_f2[4];
            float local_absmax = quant_eps;
            if (valid_pass[pass]) {
                __nv_bfloat162 w_bf2[4];
                std::memcpy(w_bf2, &w_pass[pass], sizeof(w_bf2));

#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const float2 w2 = __bfloat1622float2(w_bf2[p]);
                    const __nv_bfloat162 ybf = __float22bfloat162_rn(
                        make_float2(res_f2[pass][p].x * rstd * (w2.x + w_bias),
                                    res_f2[pass][p].y * rstd * (w2.y + w_bias)));
                    y_bf2[p] = ybf;
                    const float2 yf = __bfloat1622float2(ybf);
                    y_f2[p] = yf;
                    local_absmax = fmaxf(local_absmax, fmaxf(fabsf(yf.x), fabsf(yf.y)));
                }
                if constexpr (RETURN_BF16) {
                    int4 out_bf16_i4;
                    std::memcpy(&out_bf16_i4, y_bf2, sizeof(out_bf16_i4));
                    st_global_i4(reinterpret_cast<int4*>(output_bf16 + r * stride_bf16_row + col_off), out_bf16_i4);
                }
            }
            local_absmax = GroupReduceMax<16>(local_absmax);
            if (valid_pass[pass]) {
                float y_scale;
                if constexpr (SCALE_UE8M0) {
                    const float s_raw = fmaxf(local_absmax * (1.0f / 448.0f), 1e-10f);
                    const uint32_t s_bits = __float_as_uint(s_raw);
                    uint32_t exp_biased = ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u);
                    exp_biased = exp_biased < 254u ? exp_biased : 254u;
                    y_scale = __uint_as_float((254u - exp_biased) << 23);
                    if (lane16 == 0) {
                        const int scale_col = g >> 2;
                        const int byte_idx = g & 3;
                        reinterpret_cast<uint8_t*>(
                            static_cast<uint32_t*>(output_s) + static_cast<int64_t>(scale_col) * aligned_M + r)[byte_idx]
                            = static_cast<uint8_t>(exp_biased);
                    }
                } else {
                    const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
                    y_scale = 1.0f / s_inv;
                    if (lane16 == 0) {
                        static_cast<float*>(output_s)[static_cast<int64_t>(g) * aligned_M + r] = s_inv;
                    }
                }
                __nv_fp8x2_storage_t out_fp8x2[4];
                const float2 y_scale_2 = {y_scale, y_scale};
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 q2 = fmul2_rn(y_f2[p], y_scale_2);
                    q2.x = fminf(fmaxf(q2.x, -448.0f), 448.0f);
                    q2.y = fminf(fmaxf(q2.y, -448.0f), 448.0f);
                    out_fp8x2[p] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
                }
                int2 out_i2;
                std::memcpy(&out_i2, out_fp8x2, sizeof(out_i2));
                st_global_i2(reinterpret_cast<int2*>(output_q + r * stride_q_row + col_off), out_i2);
            }
        }
    }

    if (threadIdx.x == 0) {
        const int prev = atomicAdd(args.ctrl + 16, 1);
        if (prev == static_cast<int>(gridDim.x) - 1) {
            const int next_flag = (flag_val == 2) ? 0 : (flag_val + 1);
            const int next_clear = static_cast<int>(tot_i4) * kPeers;
            st_global_cg_i2_val(args.ctrl, next_flag, next_clear);
            st_global_cg_s32(args.ctrl + 16, 0);
        }
    }
}

template <typename KernelFn>
int query_max_active_clusters(int device_id, KernelFn kernel_fn, int cluster_size, int block_threads) {
    if (cluster_size <= 1) {
        return 0;
    }
    struct Entry {
        int dev;
        const void* fn;
        int cs;
        int bt;
        int max_clusters;
    };
    static std::mutex cache_mu;
    static std::array<Entry, 128> cache{};
    static int cache_len = 0;
    const void* fn_ptr = reinterpret_cast<const void*>(kernel_fn);
    std::lock_guard<std::mutex> lock(cache_mu);
    for (int i = 0; i < cache_len; ++i) {
        if (cache[i].dev == device_id && cache[i].fn == fn_ptr
            && cache[i].cs == cluster_size && cache[i].bt == block_threads) {
            return cache[i].max_clusters;
        }
    }
    int max_clusters = 0;
#if CUDART_VERSION >= 11080
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim.x = cluster_size;
    attr.val.clusterDim.y = 1;
    attr.val.clusterDim.z = 1;
    cfg.gridDim = dim3(cluster_size, 1, 1);
    cfg.blockDim = dim3(block_threads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    cudaError_t err = cudaOccupancyMaxActiveClusters(&max_clusters, kernel_fn, &cfg);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        max_clusters = 0;
    }
#else
    (void)kernel_fn;
    (void)block_threads;
#endif
    if (cache_len < static_cast<int>(cache.size())) {
        cache[cache_len++] = Entry{device_id, fn_ptr, cluster_size, block_threads, max_clusters};
    }
    return max_clusters;
}

template <int TP_SIZE, bool HAS_RESIDUAL, bool RETURN_BF16, bool SCALE_UE8M0>
void launch_h5120_sm90(
    const LamportState* st,
    const LamportLaunchArgs& args,
    const __nv_bfloat16* h_ptr,
    __nv_bfloat16* r_ptr,
    const __nv_bfloat16* w_ptr,
    c10::Float8_e4m3fn* q_ptr,
    void* s_ptr,
    __nv_bfloat16* bf16_ptr,
    int64_t M,
    int64_t sh,
    int64_t sr,
    int64_t sq,
    int64_t sb,
    int64_t aligned_M,
    float eps,
    float quant_eps,
    float w_bias,
    int cluster_mode,
    bool use_pdl,
    cudaStream_t stream) {
    const int sm_count = st->sm_count;
    const bool can_cluster = (st->sm_major >= 9);

    auto u2_coresident = [&](int cs, int bt) -> bool {
        if (!can_cluster || M * cs > sm_count) {
            return false;
        }
        const bool pdl = (use_pdl && can_cluster);
        int max_c = 0;
        if (cs == 8 && bt == 160) {
            max_c = pdl ? query_max_active_clusters(st->device_id, lamport_h5120_u2_kernel<160, 8, TP_SIZE, HAS_RESIDUAL, RETURN_BF16, SCALE_UE8M0, true>, 8, 160)
                        : query_max_active_clusters(st->device_id, lamport_h5120_u2_kernel<160, 8, TP_SIZE, HAS_RESIDUAL, RETURN_BF16, SCALE_UE8M0, false>, 8, 160);
        } else if (cs == 4 && bt == 320) {
            max_c = pdl ? query_max_active_clusters(st->device_id, lamport_h5120_u2_kernel<320, 4, TP_SIZE, HAS_RESIDUAL, RETURN_BF16, SCALE_UE8M0, true>, 4, 320)
                        : query_max_active_clusters(st->device_id, lamport_h5120_u2_kernel<320, 4, TP_SIZE, HAS_RESIDUAL, RETURN_BF16, SCALE_UE8M0, false>, 4, 320);
        } else if (cs == 2 && bt == 640) {
            max_c = pdl ? query_max_active_clusters(st->device_id, lamport_h5120_u2_kernel<640, 2, TP_SIZE, HAS_RESIDUAL, RETURN_BF16, SCALE_UE8M0, true>, 2, 640)
                        : query_max_active_clusters(st->device_id, lamport_h5120_u2_kernel<640, 2, TP_SIZE, HAS_RESIDUAL, RETURN_BF16, SCALE_UE8M0, false>, 2, 640);
        }
        return M <= max_c;
    };

    auto i4_coresident = [&](int cs, int bt) -> bool {
        if (!can_cluster || M * cs > sm_count) {
            return false;
        }
        const bool pdl = (use_pdl && can_cluster);
        int max_c = 0;
        if (cs == 4 && bt == 160) {
            max_c = pdl ? query_max_active_clusters(st->device_id, lamport_h5120_i4_kernel<160, 4, TP_SIZE, HAS_RESIDUAL, RETURN_BF16, SCALE_UE8M0, true, true>, 4, 160)
                        : query_max_active_clusters(st->device_id, lamport_h5120_i4_kernel<160, 4, TP_SIZE, HAS_RESIDUAL, RETURN_BF16, SCALE_UE8M0, true, false>, 4, 160);
        } else if (cs == 2 && bt == 320) {
            max_c = pdl ? query_max_active_clusters(st->device_id, lamport_h5120_i4_kernel<320, 2, TP_SIZE, HAS_RESIDUAL, RETURN_BF16, SCALE_UE8M0, true, true>, 2, 320)
                        : query_max_active_clusters(st->device_id, lamport_h5120_i4_kernel<320, 2, TP_SIZE, HAS_RESIDUAL, RETURN_BF16, SCALE_UE8M0, true, false>, 2, 320);
        }
        return M <= max_c;
    };

    int cluster_size = 1;
    int block_threads = 640;
    bool use_u2 = false;

    if (!can_cluster || cluster_mode == 2 || cluster_mode == 5) {
        cluster_size = 1;
        block_threads = 640;
    } else if (cluster_mode == 1) {
        if (u2_coresident(8, 160)) {
            use_u2 = true;
            cluster_size = 8;
            block_threads = 160;
        } else if (u2_coresident(4, 320)) {
            use_u2 = true;
            cluster_size = 4;
            block_threads = 320;
        } else if (u2_coresident(2, 640)) {
            use_u2 = true;
            cluster_size = 2;
            block_threads = 640;
        } else {
            cluster_size = 1;
            block_threads = 640;
        }
    } else if (cluster_mode == 3) {
        if (i4_coresident(4, 160)) {
            cluster_size = 4;
            block_threads = 160;
        } else {
            cluster_size = 1;
            block_threads = 640;
        }
    } else if (cluster_mode == 4) {
        if (i4_coresident(4, 160)) {
            cluster_size = 4;
            block_threads = 160;
        } else if (i4_coresident(2, 320)) {
            cluster_size = 2;
            block_threads = 320;
        } else {
            cluster_size = 1;
            block_threads = 640;
        }
    } else if (cluster_mode == 6) {
        if (u2_coresident(8, 160)) {
            use_u2 = true;
            cluster_size = 8;
            block_threads = 160;
        } else if (u2_coresident(4, 320)) {
            use_u2 = true;
            cluster_size = 4;
            block_threads = 320;
        } else if (u2_coresident(2, 640)) {
            use_u2 = true;
            cluster_size = 2;
            block_threads = 640;
        } else {
            cluster_size = 1;
            block_threads = 640;
        }
    } else if (cluster_mode == 7) {
        if (M <= 16 && u2_coresident(8, 160)) {
            use_u2 = true;
            cluster_size = 8;
            block_threads = 160;
        } else if (u2_coresident(2, 640)) {
            use_u2 = true;
            cluster_size = 2;
            block_threads = 640;
        } else {
            cluster_size = 1;
            block_threads = 640;
        }
    } else {
        // Default auto (mode 0): require full SM and active-cluster co-residency so
        // cross-CTA Lamport spinning across peers cannot deadlock.
        if (M <= 16 && u2_coresident(8, 160)) {
            use_u2 = true;
            cluster_size = 8;
            block_threads = 160;
        } else if (M <= 16 && u2_coresident(4, 320)) {
            use_u2 = true;
            cluster_size = 4;
            block_threads = 320;
        } else if (M <= 16 && u2_coresident(2, 640)) {
            use_u2 = true;
            cluster_size = 2;
            block_threads = 640;
        } else {
            cluster_size = 1;
            block_threads = 640;
        }
    }

    int64_t cluster_num;
    if (use_u2 || (cluster_size == 1 && cluster_mode != 2)) {
        // Force 1 token per cluster/CTA (mode 2 exercises SM-clamped multi-token i4).
        cluster_num = M;
    } else {
        const int64_t min_clusters = (M + 1) / 2;
        cluster_num = std::max(min_clusters, std::min<int64_t>(M, std::max(1, sm_count / cluster_size)));
    }
    const int grid_x = static_cast<int>(cluster_num * cluster_size);
    const bool single_token = (cluster_num >= M);

    auto invoke_ex = [&](auto kernel_fn) {
        if (cluster_size == 1 && (!can_cluster || !use_pdl)) {
            kernel_fn<<<grid_x, block_threads, 0, stream>>>(
                args, h_ptr, r_ptr, w_ptr, q_ptr, s_ptr, bf16_ptr,
                M, sh, sr, sq, sb, aligned_M, eps, quant_eps, w_bias);
            C10_CUDA_KERNEL_LAUNCH_CHECK();
            return;
        }
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute attrs[2]{};
        cfg.gridDim = dim3(grid_x, 1, 1);
        cfg.blockDim = dim3(block_threads, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        int nattrs = 0;
        if (can_cluster) {
            if (use_pdl) {
                attrs[nattrs].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attrs[nattrs].val.programmaticStreamSerializationAllowed = 1;
                ++nattrs;
            }
            if (cluster_size > 1) {
                attrs[nattrs].id = cudaLaunchAttributeClusterDimension;
                attrs[nattrs].val.clusterDim.x = cluster_size;
                attrs[nattrs].val.clusterDim.y = 1;
                attrs[nattrs].val.clusterDim.z = 1;
                ++nattrs;
            }
        }
        cfg.attrs = attrs;
        cfg.numAttrs = nattrs;
        C10_CUDA_CHECK(cudaLaunchKernelEx(
            &cfg, kernel_fn, args, h_ptr, r_ptr, w_ptr, q_ptr, s_ptr, bf16_ptr,
            M, sh, sr, sq, sb, aligned_M, eps, quant_eps, w_bias));
    };

    if (use_u2) {
        auto dispatch_u2 = [&](auto bt_tag, auto cs_tag) {
            constexpr int BT = decltype(bt_tag)::value;
            constexpr int CS = decltype(cs_tag)::value;
            if (use_pdl && can_cluster) {
                invoke_ex(lamport_h5120_u2_kernel<BT, CS, TP_SIZE, HAS_RESIDUAL, RETURN_BF16, SCALE_UE8M0, true>);
            } else {
                invoke_ex(lamport_h5120_u2_kernel<BT, CS, TP_SIZE, HAS_RESIDUAL, RETURN_BF16, SCALE_UE8M0, false>);
            }
        };
        if (cluster_size == 8) {
            dispatch_u2(std::integral_constant<int, 160>{}, std::integral_constant<int, 8>{});
        } else if (cluster_size == 4) {
            dispatch_u2(std::integral_constant<int, 320>{}, std::integral_constant<int, 4>{});
        } else {
            dispatch_u2(std::integral_constant<int, 640>{}, std::integral_constant<int, 2>{});
        }
        return;
    }

    auto dispatch_pdl = [&](auto bt_tag, auto cs_tag, auto st_tag) {
        constexpr int BT = decltype(bt_tag)::value;
        constexpr int CS = decltype(cs_tag)::value;
        constexpr bool ST = decltype(st_tag)::value;
        if (use_pdl && can_cluster) {
            invoke_ex(lamport_h5120_i4_kernel<BT, CS, TP_SIZE, HAS_RESIDUAL, RETURN_BF16, SCALE_UE8M0, ST, true>);
        } else {
            invoke_ex(lamport_h5120_i4_kernel<BT, CS, TP_SIZE, HAS_RESIDUAL, RETURN_BF16, SCALE_UE8M0, ST, false>);
        }
    };

    if (cluster_size == 4) {
        dispatch_pdl(std::integral_constant<int, 160>{}, std::integral_constant<int, 4>{}, std::true_type{});
    } else if (cluster_size == 2) {
        dispatch_pdl(std::integral_constant<int, 320>{}, std::integral_constant<int, 2>{}, std::true_type{});
    } else {
        if (single_token) {
            dispatch_pdl(std::integral_constant<int, 640>{}, std::integral_constant<int, 1>{}, std::true_type{});
        } else {
            dispatch_pdl(std::integral_constant<int, 640>{}, std::integral_constant<int, 1>{}, std::false_type{});
        }
    }
}

void validate_args(const at::Tensor& hidden_states,
                   const std::optional<at::Tensor>& residual,
                   const at::Tensor& weight,
                   int64_t M,
                   int64_t K) {
    TORCH_CHECK(hidden_states.is_cuda() && hidden_states.scalar_type() == at::ScalarType::BFloat16,
                "hidden_states must be CUDA bfloat16");
    TORCH_CHECK(hidden_states.dim() == 2, "hidden_states must be 2D");
    TORCH_CHECK(K > 0 && K <= kMaxHidden && (K % 128 == 0),
                "hidden_states K=", K, " must satisfy 0 < K <= 8192 and K % 128 == 0");
    TORCH_CHECK(M >= 0 && M <= kMaxDecodeRows, "M=", M, " exceeds cap ", kMaxDecodeRows);
    TORCH_CHECK(hidden_states.stride(1) == 1 && (hidden_states.stride(0) % 8 == 0)
                    && (M == 0 || reinterpret_cast<uintptr_t>(hidden_states.data_ptr()) % 16 == 0),
                "hidden_states must be 16B aligned");
    TORCH_CHECK(weight.is_cuda() && weight.device() == hidden_states.device()
                    && weight.scalar_type() == at::ScalarType::BFloat16 && weight.dim() == 1
                    && weight.size(0) == K && weight.stride(0) == 1
                    && reinterpret_cast<uintptr_t>(weight.data_ptr()) % 16 == 0,
                "weight must be contiguous 16B-aligned CUDA bfloat16 [K]");
    if (residual.has_value()) {
        const auto& res = residual.value();
        TORCH_CHECK(res.is_cuda() && res.device() == hidden_states.device()
                        && res.scalar_type() == at::ScalarType::BFloat16 && res.dim() == 2
                        && res.size(0) == M && res.size(1) == K && res.stride(1) == 1
                        && (res.stride(0) % 8 == 0)
                        && (M == 0 || reinterpret_cast<uintptr_t>(res.data_ptr()) % 16 == 0),
                    "residual must match hidden_states shape/dtype and be 16B aligned");
    }
}

uint64_t fnv1a64_file(const char* path) {
    std::FILE* fp = std::fopen(path, "rb");
    if (fp == nullptr) {
        return 0;
    }
    char buf[128]{};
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

uint64_t local_boot_hash() {
    uint64_t h = fnv1a64_file("/proc/sys/kernel/random/boot_id");
    if (h == 0) {
        h = fnv1a64_file("/etc/machine-id");
    }
    return h;
}

uint64_t local_instance_id() {
    static std::mutex id_mu;
    static pid_t cached_pid = -1;
    static uint64_t cached_id = 0;
    std::lock_guard<std::mutex> lock(id_mu);
    const pid_t pid = getpid();
    if (cached_id == 0 || cached_pid != pid) {
        std::random_device rd;
        uint64_t v = (static_cast<uint64_t>(rd()) << 32) ^ static_cast<uint64_t>(rd());
        v ^= static_cast<uint64_t>(pid) * 0x9e3779b97f4a7c15ull;
        cached_id = (v != 0) ? v : 1ull;
        cached_pid = pid;
    }
    return cached_id;
}

}  // namespace

at::Tensor lamport_create_handle(int64_t tp_rank, int64_t tp_size, int64_t device_id,
                                 int64_t max_tokens, int64_t max_hidden) {
    std::lock_guard<std::mutex> lock(g_mu);
    cleanup_locked(g_pending);

    TORCH_CHECK(tp_size == 1 || tp_size == 2 || tp_size == 4 || tp_size == 8,
                "lamport_create_handle: unsupported tp_size=", tp_size);
    TORCH_CHECK(tp_rank >= 0 && tp_rank < tp_size, "lamport_create_handle: invalid tp_rank=", tp_rank);
    TORCH_CHECK(max_tokens > 0 && max_tokens <= kMaxDecodeRows, "invalid max_tokens");
    TORCH_CHECK(max_hidden > 0 && max_hidden <= kMaxHidden && (max_hidden % 128 == 0), "invalid max_hidden");

    const c10::cuda::CUDAGuard guard(static_cast<int>(device_id));
    cudaDeviceProp prop{};
    C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, static_cast<int>(device_id)));

    const size_t peers = static_cast<size_t>(std::max<int64_t>(0, tp_size - 1));
    size_t raw_slot = peers * static_cast<size_t>(max_tokens) * static_cast<size_t>(max_hidden) * sizeof(__nv_bfloat16);
    if (raw_slot == 0) {
        raw_slot = 4096;
    }
    const size_t slot_stride = ((raw_slot + 4095) / 4096) * 4096;
    const size_t total_ws = slot_stride * kNumBufs;

    auto st = std::make_shared<LamportState>();
    st->device_id = static_cast<int>(device_id);
    st->tp_rank = static_cast<int>(tp_rank);
    st->tp_size = static_cast<int>(tp_size);
    st->sm_count = std::max(1, prop.multiProcessorCount);
    st->sm_major = prop.major;
    st->max_tokens = static_cast<int>(max_tokens);
    st->max_hidden = static_cast<int>(max_hidden);
    st->slot_stride_bytes = slot_stride;

    C10_CUDA_CHECK(cudaMalloc(&st->local_ws, total_ws));
    C10_CUDA_CHECK(cudaMalloc(&st->local_ctrl, 128));
    C10_CUDA_CHECK(cudaMemset(st->local_ctrl, 0, 128));

    const size_t u32_count = total_ws / sizeof(uint32_t);
    const int threads = 256;
    const int blocks = static_cast<int>(std::min<size_t>((u32_count + threads - 1) / threads, 1024));
    fill_neg_zero_u32_kernel<<<blocks, threads>>>(reinterpret_cast<uint32_t*>(st->local_ws), u32_count);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    C10_CUDA_CHECK(cudaDeviceSynchronize());

    LamportHandlePacket pkt{};
    if (tp_size > 1) {
        C10_CUDA_CHECK(cudaIpcGetMemHandle(&pkt.ipc_handle, st->local_ws));
    }
    pkt.raw_ptr = reinterpret_cast<uintptr_t>(st->local_ws);
    pkt.slot_stride_bytes = slot_stride;
    pkt.instance_id = local_instance_id();
    pkt.boot_hash = local_boot_hash();
    pkt.pid = getpid();
    pkt.device_id = static_cast<int>(device_id);
    pkt.tp_rank = static_cast<int>(tp_rank);
    pkt.tp_size = static_cast<int>(tp_size);

    g_pending = std::move(st);

    auto out = at::empty({static_cast<int64_t>(sizeof(LamportHandlePacket))},
                         at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    std::memcpy(out.data_ptr<uint8_t>(), &pkt, sizeof(LamportHandlePacket));
    return out;
}

bool lamport_connect_peers(const at::Tensor& all_pkts_cpu, int64_t tp_rank,
                           int64_t tp_size, int64_t device_id) {
    std::lock_guard<std::mutex> lock(g_mu);
    if (!g_pending || g_pending->tp_rank != tp_rank || g_pending->tp_size != tp_size
        || g_pending->device_id != device_id) {
        cleanup_locked(g_pending);
        return false;
    }
    if (all_pkts_cpu.numel() != static_cast<int64_t>(tp_size * sizeof(LamportHandlePacket))) {
        cleanup_locked(g_pending);
        return false;
    }

    if (g_active) {
        g_fast.store(nullptr, std::memory_order_release);
        cleanup_locked(g_active);
    }

    const c10::cuda::CUDAGuard guard(static_cast<int>(device_id));
    const auto* pkts = reinterpret_cast<const LamportHandlePacket*>(all_pkts_cpu.data_ptr<uint8_t>());
    const pid_t self_pid = getpid();
    const uint64_t self_instance_id = local_instance_id();
    const uint64_t self_boot_hash = local_boot_hash();
    bool ok = true;

    for (int r = 0; r < tp_size; ++r) {
        const auto& pkt = pkts[r];
        if (pkt.tp_rank != r || pkt.tp_size != tp_size
            || pkt.slot_stride_bytes != g_pending->slot_stride_bytes) {
            ok = false;
            break;
        }
        if (r == tp_rank) {
            g_pending->peer_ws[r] = g_pending->local_ws;
            g_pending->peer_opened_ipc[r] = false;
            continue;
        }
        if (pkt.boot_hash != 0 && self_boot_hash != 0 && pkt.boot_hash != self_boot_hash) {
            ok = false;
            break;
        }
        if (pkt.device_id != g_pending->device_id) {
            int can_access = 0;
            if (cudaDeviceCanAccessPeer(&can_access, g_pending->device_id, pkt.device_id) != cudaSuccess
                || can_access == 0) {
                (void)cudaGetLastError();
                ok = false;
                break;
            }
            cudaError_t perr = cudaDeviceEnablePeerAccess(pkt.device_id, 0);
            if (perr != cudaSuccess && perr != cudaErrorPeerAccessAlreadyEnabled) {
                (void)cudaGetLastError();
                ok = false;
                break;
            }
            if (perr == cudaErrorPeerAccessAlreadyEnabled) {
                (void)cudaGetLastError();
            }
        }
        const bool same_process = (pkt.instance_id != 0 && pkt.instance_id == self_instance_id
                                   && pkt.boot_hash == self_boot_hash && pkt.pid == self_pid);
        if (same_process) {
            g_pending->peer_ws[r] = reinterpret_cast<uint8_t*>(pkt.raw_ptr);
            g_pending->peer_opened_ipc[r] = false;
        } else {
            void* remote_ptr = nullptr;
            cudaError_t ierr = cudaIpcOpenMemHandle(&remote_ptr, pkt.ipc_handle, cudaIpcMemLazyEnablePeerAccess);
            if (ierr != cudaSuccess || remote_ptr == nullptr) {
                (void)cudaGetLastError();
                ok = false;
                break;
            }
            g_pending->peer_ws[r] = static_cast<uint8_t*>(remote_ptr);
            g_pending->peer_opened_ipc[r] = true;
        }
    }

    if (!ok) {
        cleanup_locked(g_pending);
        return false;
    }

    g_pending->connected = true;
    g_active = std::move(g_pending);
    g_fast.store(g_active.get(), std::memory_order_release);
    return true;
}

void lamport_destroy() {
    std::lock_guard<std::mutex> lock(g_mu);
    g_fast.store(nullptr, std::memory_order_release);
    cleanup_locked(g_active);
    cleanup_locked(g_pending);
}

bool lamport_is_ready() {
    return ready_state() != nullptr;
}

int64_t lamport_tp_size() {
    const LamportState* st = ready_state();
    return st ? static_cast<int64_t>(st->tp_size) : 0;
}

int64_t lamport_sm_count() {
    const LamportState* st = ready_state();
    return st ? static_cast<int64_t>(st->sm_count) : 0;
}

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor>
lamport_fused_ar_res_norm_quant_op(
    const at::Tensor& hidden_states,
    const std::optional<at::Tensor>& residual,
    const at::Tensor& weight,
    double eps,
    bool return_bf16,
    bool scale_ue8m0,
    bool plus_one,
    int64_t cluster_mode,
    bool use_pdl) {
    const LamportState* st = ready_state();
    TORCH_CHECK(st != nullptr, "lamport workspace is not initialized");
    const int tp_size = st->tp_size;
    TORCH_CHECK(hidden_states.dim() == 2, "hidden_states must be 2D");
    const int64_t M = hidden_states.size(0);
    const int64_t K = hidden_states.size(1);
    TORCH_CHECK(M <= st->max_tokens && K <= st->max_hidden,
                "input (", M, ",", K, ") exceeds workspace cap (",
                st->max_tokens, ",", st->max_hidden, ")");
    validate_args(hidden_states, residual, weight, M, K);

    const c10::cuda::CUDAGuard guard(hidden_states.device());
    const int H = static_cast<int>(K);
    const int ngroups = H / 128;
    const int scale_cols = (ngroups + 3) / 4;
    const int scale_dim = scale_ue8m0 ? scale_cols : ngroups;
    const int64_t aligned_M = (M + 3) / 4 * 4;
    const auto scale_dtype = scale_ue8m0 ? at::ScalarType::Int : at::ScalarType::Float;

    at::Tensor y_fp8 = at::empty({M, K}, hidden_states.options().dtype(at::ScalarType::Float8_e4m3fn));
    at::Tensor scales_s = (scale_ue8m0 && (ngroups % 4 != 0))
                              ? at::zeros({scale_dim, aligned_M}, hidden_states.options().dtype(scale_dtype))
                              : at::empty({scale_dim, aligned_M}, hidden_states.options().dtype(scale_dtype));
    at::Tensor scales = scales_s.as_strided({M, scale_dim}, {1, M > 0 ? aligned_M : 1});
    std::optional<at::Tensor> y_bf16 = std::nullopt;
    if (return_bf16) {
        y_bf16 = at::empty({M, K}, hidden_states.options().dtype(at::ScalarType::BFloat16));
    }
    at::Tensor r_out = residual.has_value()
                           ? residual.value()
                           : at::empty({M, K}, hidden_states.options().dtype(at::ScalarType::BFloat16));

    if (M > 0) {
        LamportLaunchArgs args{};
        for (int i = 0; i < tp_size; ++i) {
            args.peer_ws[i] = st->peer_ws[i];
        }
        args.ctrl = st->local_ctrl;
        args.slot_stride_bytes = st->slot_stride_bytes;
        args.my_rank = st->tp_rank;

        const auto* h_ptr = reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr());
        auto* rout_ptr = reinterpret_cast<__nv_bfloat16*>(r_out.data_ptr());
        const auto* w_ptr = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
        auto* q_ptr = static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr());
        void* s_ptr = scales_s.data_ptr();
        auto* bf16_ptr = return_bf16 ? reinterpret_cast<__nv_bfloat16*>(y_bf16->data_ptr()) : nullptr;

        const int64_t sh = hidden_states.stride(0);
        const int64_t sr = r_out.stride(0);
        const int64_t sq = y_fp8.stride(0);
        const int64_t sb = return_bf16 ? y_bf16->stride(0) : 0;
        const float feps = static_cast<float>(eps);
        const float w_bias = plus_one ? 1.0f : 0.0f;
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

        if (H == kFastH) {
            auto dispatch_flags = [&](auto tp_tag) {
                constexpr int TP = decltype(tp_tag)::value;
                auto dispatch_ue8 = [&](auto res_tag, auto bf16_tag) {
                    if (scale_ue8m0) {
                        launch_h5120_sm90<TP, decltype(res_tag)::value, decltype(bf16_tag)::value, true>(
                            st, args, h_ptr, rout_ptr, w_ptr, q_ptr, s_ptr, bf16_ptr,
                            M, sh, sr, sq, sb, aligned_M, feps, 1e-4f, w_bias,
                            static_cast<int>(cluster_mode), use_pdl, stream);
                    } else {
                        launch_h5120_sm90<TP, decltype(res_tag)::value, decltype(bf16_tag)::value, false>(
                            st, args, h_ptr, rout_ptr, w_ptr, q_ptr, s_ptr, bf16_ptr,
                            M, sh, sr, sq, sb, aligned_M, feps, 1e-4f, w_bias,
                            static_cast<int>(cluster_mode), use_pdl, stream);
                    }
                };
                auto dispatch_bf16 = [&](auto res_tag) {
                    if (return_bf16) dispatch_ue8(res_tag, std::true_type{});
                    else dispatch_ue8(res_tag, std::false_type{});
                };
                if (residual.has_value()) dispatch_bf16(std::true_type{});
                else dispatch_bf16(std::false_type{});
            };
            if (tp_size == 1) dispatch_flags(std::integral_constant<int, 1>{});
            else if (tp_size == 2) dispatch_flags(std::integral_constant<int, 2>{});
            else if (tp_size == 4) dispatch_flags(std::integral_constant<int, 4>{});
            else dispatch_flags(std::integral_constant<int, 8>{});
        } else {
            const int grid_x = static_cast<int>(std::min<int64_t>(M, std::max(1, std::min(st->sm_count, 64))));
            const float inv_K = 1.0f / static_cast<float>(H);
            auto dispatch_gen = [&](auto tp_tag) {
                constexpr int TP = decltype(tp_tag)::value;
                auto d_ue8 = [&](auto res_tag, auto bf16_tag) {
                    constexpr bool R = decltype(res_tag)::value;
                    constexpr bool B = decltype(bf16_tag)::value;
                    if (scale_ue8m0) {
                        lamport_generic_i4_kernel<TP, R, B, true><<<grid_x, 512, 0, stream>>>(
                            args, h_ptr, rout_ptr, w_ptr, q_ptr, s_ptr, bf16_ptr,
                            M, H, ngroups, sh, sr, sq, sb, aligned_M, inv_K, feps, 1e-4f, w_bias);
                    } else {
                        lamport_generic_i4_kernel<TP, R, B, false><<<grid_x, 512, 0, stream>>>(
                            args, h_ptr, rout_ptr, w_ptr, q_ptr, s_ptr, bf16_ptr,
                            M, H, ngroups, sh, sr, sq, sb, aligned_M, inv_K, feps, 1e-4f, w_bias);
                    }
                    C10_CUDA_KERNEL_LAUNCH_CHECK();
                };
                auto d_bf16 = [&](auto res_tag) {
                    if (return_bf16) d_ue8(res_tag, std::true_type{});
                    else d_ue8(res_tag, std::false_type{});
                };
                if (residual.has_value()) d_bf16(std::true_type{});
                else d_bf16(std::false_type{});
            };
            if (tp_size == 1) dispatch_gen(std::integral_constant<int, 1>{});
            else if (tp_size == 2) dispatch_gen(std::integral_constant<int, 2>{});
            else if (tp_size == 4) dispatch_gen(std::integral_constant<int, 4>{});
            else dispatch_gen(std::integral_constant<int, 8>{});
        }
    }

    return std::make_tuple(y_fp8, scales, y_bf16, r_out);
}
"""


def _resolve_cuda13_compat_include_dir() -> Optional[str]:
    """Return a clean header dir with only missing CUDA wheel headers (e.g. cublas/cusparse/cusolver).

    Never expose site-packages/nvidia/cu*/include directly to -isystem because it contains
    headers such as driver_types.h that collide with /usr/local/cuda/include.
    """
    needed = ("cublas_v2.h", "cusparse.h", "cusolverDn.h")
    try:
        from torch.utils.cpp_extension import CUDA_HOME as torch_cuda_home
    except Exception:
        torch_cuda_home = None

    cuda_bases = []
    for base in [
        torch_cuda_home,
        "/usr/local/cuda",
        *sorted(glob.glob("/usr/local/cuda-*"), reverse=True),
    ]:
        if base and base not in cuda_bases:
            cuda_bases.append(base)

    cuda_inc = ""
    for base in cuda_bases:
        inc = os.path.join(base, "include")
        if os.path.isdir(inc):
            cuda_inc = inc
            if all(os.path.isfile(os.path.join(inc, hdr)) for hdr in needed):
                return None
            break

    existing_cuda_headers = set()
    if cuda_inc and os.path.isdir(cuda_inc):
        try:
            existing_cuda_headers = set(os.listdir(cuda_inc))
        except OSError:
            existing_cuda_headers = set()

    search_dirs = []

    site_roots = []
    try:
        site_roots.extend(site.getsitepackages())
    except Exception:
        pass
    try:
        user_site = site.getusersitepackages()
        if user_site:
            site_roots.append(user_site)
    except Exception:
        pass
    torch_dir = os.path.dirname(os.path.abspath(torch.__file__))
    site_roots.append(os.path.dirname(torch_dir))
    site_roots.extend([p for p in sys.path if p])

    seen_roots = set()
    for root in site_roots:
        if not root or root in seen_roots or not os.path.isdir(root):
            continue
        seen_roots.add(root)
        nv_root = os.path.join(root, "nvidia")
        if not os.path.isdir(nv_root):
            continue
        for sub in ("cu13", "cu12", "cublas", "cusparse", "cusolver"):
            inc = os.path.join(nv_root, sub, "include")
            if os.path.isdir(inc) and inc not in search_dirs:
                search_dirs.append(inc)
        for inc in sorted(glob.glob(os.path.join(nv_root, "*", "include"))):
            if os.path.isdir(inc) and inc not in search_dirs:
                search_dirs.append(inc)

    matched: Dict[str, str] = {}
    for inc in search_dirs:
        for path in sorted(glob.glob(os.path.join(inc, "*.h"))):
            name = os.path.basename(path)
            if (
                name not in existing_cuda_headers
                and name not in matched
                and os.path.isfile(path)
            ):
                matched[name] = path

    if not all(hdr in matched for hdr in needed):
        return None

    compat_dir = f"/tmp/rtp_lamport_cu13_hdr_{os.getuid()}"
    os.makedirs(compat_dir, exist_ok=True)
    for name, src in matched.items():
        dst = os.path.join(compat_dir, name)
        try:
            if os.path.islink(dst) and os.readlink(dst) == src:
                continue
        except OSError:
            pass
        tmp_dst = f"{dst}.tmp.{os.getpid()}"
        try:
            if os.path.lexists(tmp_dst):
                os.unlink(tmp_dst)
            os.symlink(src, tmp_dst)
            os.replace(tmp_dst, dst)
        except OSError:
            try:
                if os.path.lexists(tmp_dst):
                    os.unlink(tmp_dst)
            except OSError:
                pass
    return compat_dir


def _all_reduce_min_flag(
    flag: bool,
    process_group: Optional[dist.ProcessGroup],
    device: torch.device,
) -> bool:
    backend = ""
    try:
        backend = dist.get_backend(process_group)
    except Exception:
        backend = ""
    tensor_dev = torch.device("cpu") if backend == "gloo" else device
    t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=tensor_dev)
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=process_group)
    return bool(int(t.item()) == 1)


def _get_ext_name_and_flags() -> tuple[str, list[str], list[str]]:
    extra_cflags = ["-O3", "-std=c++17"]
    extra_cuda_cflags = ["-O3", "--use_fast_math", "-lineinfo", "-std=c++17"]
    major, minor = torch.cuda.get_device_capability()
    arch = major * 10 + minor
    if arch >= 90:
        extra_cuda_cflags.append(f"-gencode=arch=compute_{arch},code=sm_{arch}")
    compat_hdr = _resolve_cuda13_compat_include_dir()
    if compat_hdr and os.path.isdir(compat_hdr):
        extra_cflags.extend(["-isystem", compat_hdr])
        extra_cuda_cflags.extend(["-isystem", compat_hdr])

    hasher = hashlib.sha256()
    for part in (
        _CPP_SOURCE,
        _CUDA_SOURCE,
        f"arch={arch}",
        *extra_cflags,
        "--cuda--",
        *extra_cuda_cflags,
    ):
        hasher.update(part.encode("utf-8"))
        hasher.update(b"\0")
    digest = hasher.hexdigest()[:12]
    ext_name = f"rtp_lamport_fused_ar_quant_sm{arch}_{digest}"
    return ext_name, extra_cflags, extra_cuda_cflags


def _resolve_torch_ext_build_dir(cpp_extension: Any, ext_name: str) -> str:
    get_build_dir = getattr(cpp_extension, "_get_build_directory", None)
    if callable(get_build_dir):
        return os.path.normpath(get_build_dir(ext_name, verbose=False))

    get_default_root = getattr(cpp_extension, "get_default_build_root", None)
    base_root = (
        get_default_root()
        if callable(get_default_root)
        else os.path.join(os.path.expanduser("~"), ".cache", "torch_extensions")
    )
    py_tag = (
        f"py{sys.version_info.major}{sys.version_info.minor}"
        f"{getattr(sys, 'abiflags', '')}"
    )
    if getattr(torch.version, "hip", None) is not None:
        accel_tag = f"rocm{torch.version.hip.replace('.', '')}"
    elif getattr(torch.version, "cuda", None) is not None:
        accel_tag = f"cu{torch.version.cuda.replace('.', '')}"
    else:
        accel_tag = "cpu"
    ext_root = os.path.join(base_root, f"{py_tag}_{accel_tag}")

    build_dir = os.path.join(ext_root, ext_name)
    os.makedirs(build_dir, exist_ok=True)
    return os.path.normpath(build_dir)


def _get_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    with _EXT_LOCK:
        if _EXT is not None:
            return _EXT
        from torch.utils import cpp_extension

        ext_name, extra_cflags, extra_cuda_cflags = _get_ext_name_and_flags()
        build_dir = _resolve_torch_ext_build_dir(cpp_extension, ext_name)
        ext_root = os.path.dirname(build_dir)
        os.makedirs(ext_root, exist_ok=True)
        flock_path = os.path.join(ext_root, f"{ext_name}.flock")
        baton_lock = os.path.join(build_dir, "lock")

        with open(flock_path, "a+") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                # PyTorch's FileBaton lock is not released if a worker is SIGKILLed.
                # Because this process holds the exclusive flock for ext_name, any
                # remaining FileBaton lock file inside build_dir is stale.
                if os.path.lexists(baton_lock):
                    try:
                        os.unlink(baton_lock)
                    except FileNotFoundError:
                        pass
                _EXT = cpp_extension.load_inline(
                    name=ext_name,
                    cpp_sources=[_CPP_SOURCE],
                    cuda_sources=[_CUDA_SOURCE],
                    functions=[
                        "lamport_create_handle",
                        "lamport_connect_peers",
                        "lamport_destroy",
                        "lamport_is_ready",
                        "lamport_tp_size",
                        "lamport_sm_count",
                        "lamport_fused_ar_res_norm_quant_op",
                    ],
                    with_cuda=True,
                    extra_cflags=extra_cflags,
                    extra_cuda_cflags=extra_cuda_cflags,
                    build_directory=build_dir,
                    verbose=False,
                )
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        return _EXT


def init_lamport_fused_ar(
    process_group: Optional[dist.ProcessGroup],
    device: torch.device,
    tp_rank: int,
    tp_size: int,
    max_tokens: int = _MAX_DECODE_ROWS,
    hidden_dim: int = _MAX_HIDDEN,
    force: bool = False,
) -> bool:
    """Initialize triple-buffered SM90 Lamport CUDA-IPC workspace."""
    global _ACTIVE_TP_SIZE
    if not force and not lamport_fused_ar_norm_quant_enabled(device):
        return False
    allowed_tps = (1, 2, 4, 8) if force else (2, 4, 8)
    if (
        tp_size not in allowed_tps
        or not torch.cuda.is_available()
        or torch.version.hip is not None
    ):
        return False
    if tp_size > 1 and (process_group is None or not dist.is_initialized()):
        return False

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    ext = None
    ok = False
    dist_sync = tp_size > 1 and dist.is_initialized()
    try:
        # Rank 0 compiles first to populate cache before peers load; keep all ranks
        # synchronized via MIN all-reduce so any failure falls back without deadlock.
        if dist_sync:
            rank0_ok = True
            if tp_rank == 0:
                try:
                    ext = _get_ext()
                except Exception as exc:
                    rank0_ok = False
                    logging.warning(
                        "[rank tp=%d/%d] init_lamport_fused_ar JIT compile failed, falling back: %s",
                        tp_rank,
                        tp_size,
                        exc,
                    )
            if not _all_reduce_min_flag(rank0_ok, process_group, device):
                _ACTIVE_TP_SIZE = 0
                return False
            dist.barrier(group=process_group)

        local_ok = True
        local_pkt_cpu = None
        try:
            if ext is None:
                ext = _get_ext()
            local_pkt_cpu = ext.lamport_create_handle(
                int(tp_rank),
                int(tp_size),
                int(dev_idx),
                int(max_tokens),
                int(hidden_dim),
            )
        except Exception as exc:
            local_ok = False
            logging.warning(
                "[rank tp=%d/%d] init_lamport_fused_ar handle setup failed, falling back: %s",
                tp_rank,
                tp_size,
                exc,
            )

        if dist_sync:
            if not _all_reduce_min_flag(local_ok, process_group, device):
                if _EXT is not None:
                    try:
                        _EXT.lamport_destroy()
                    except Exception:
                        pass
                _ACTIVE_TP_SIZE = 0
                return False
        elif not local_ok:
            if _EXT is not None:
                try:
                    _EXT.lamport_destroy()
                except Exception:
                    pass
            _ACTIVE_TP_SIZE = 0
            return False

        assert ext is not None and local_pkt_cpu is not None
        if tp_size > 1:
            local_pkt_gpu = local_pkt_cpu.to(device=device)
            all_pkts_gpu = torch.empty(
                (tp_size, local_pkt_cpu.numel()), dtype=torch.uint8, device=device
            )
            dist.all_gather_into_tensor(
                all_pkts_gpu, local_pkt_gpu, group=process_group
            )
            all_pkts_cpu = all_pkts_gpu.cpu().contiguous().view(-1)
        else:
            all_pkts_cpu = local_pkt_cpu.cpu().contiguous().view(-1)

        ok = bool(
            ext.lamport_connect_peers(
                all_pkts_cpu, int(tp_rank), int(tp_size), int(dev_idx)
            )
        )
        if dist_sync:
            ok = _all_reduce_min_flag(ok, process_group, device)
            if ok:
                dist.barrier(group=process_group)
    except Exception as exc:
        logging.warning(
            "[rank tp=%d/%d] init_lamport_fused_ar failed, falling back: %s",
            tp_rank,
            tp_size,
            exc,
        )
        try:
            if _EXT is not None:
                _EXT.lamport_destroy()
        except Exception:
            pass
        _ACTIVE_TP_SIZE = 0
        return False

    if not ok:
        try:
            if _EXT is not None:
                _EXT.lamport_destroy()
        except Exception:
            pass
        _ACTIVE_TP_SIZE = 0
        return False

    _ACTIVE_TP_SIZE = int(tp_size)
    logging.info(
        "[rank tp=%d/%d dev=%d] initialized SM90 Lamport fused AR+RMSNorm+FP8 IPC workspace "
        "(max_tokens=%d, hidden=%d)",
        tp_rank,
        tp_size,
        dev_idx,
        max_tokens,
        hidden_dim,
    )
    return True


def destroy_lamport_fused_ar() -> None:
    global _ACTIVE_TP_SIZE, _COLLECTIVE_TORCH_CACHE, _RMS_NORM_CLS
    _ACTIVE_TP_SIZE = 0
    _COLLECTIVE_TORCH_CACHE = None
    _RMS_NORM_CLS = None
    _TP_GROUP_INFO_CACHE.clear()
    if _EXT is not None:
        try:
            _EXT.lamport_destroy()
        except Exception:
            pass


def lamport_fused_ar_is_ready() -> bool:
    return _ACTIVE_TP_SIZE > 0 and _EXT is not None and bool(_EXT.lamport_is_ready())


def get_lamport_tp_size() -> int:
    return _ACTIVE_TP_SIZE


def _valid_bf16_2d(
    tensor: torch.Tensor, expected_rows: int, expected_cols: int, dev: torch.device
) -> bool:
    return (
        tensor.is_cuda
        and tensor.device == dev
        and tensor.dtype == torch.bfloat16
        and tensor.ndim == 2
        and tensor.shape[0] == expected_rows
        and tensor.shape[1] == expected_cols
        and tensor.stride(1) == 1
        and tensor.stride(0) % 8 == 0
        and (expected_rows == 0 or tensor.data_ptr() % 16 == 0)
        and not tensor.requires_grad
    )


def _select_fp8_quant_mode(
    consumer: Optional[nn.Module], m: int, k: int, enable_fusion: bool
) -> Optional[bool]:
    if not enable_fusion or consumer is None:
        return None
    if not callable(getattr(consumer, "forward_quantized_input", None)):
        return None
    supports_fp32 = getattr(consumer, "supports_forward_quantized_fp32", None)
    if callable(supports_fp32) and supports_fp32(m, k):
        return False
    supports_ue8m0 = getattr(consumer, "supports_forward_quantized_ue8m0", None)
    if callable(supports_ue8m0) and supports_ue8m0(m, k):
        return True
    return None


def probe_lamport_fused_ar_quant(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    norm: Optional[nn.Module],
    consumer: Optional[nn.Module],
    tp_size: int,
    enable_fusion: bool,
) -> Optional[Dict[str, Any]]:
    if (
        not enable_fusion
        or tp_size not in (2, 4, 8)
        or _ACTIVE_TP_SIZE != tp_size
        or not lamport_fused_ar_is_ready()
        or hidden_states.ndim != 2
        or not hidden_states.is_cuda
        or not lamport_fused_ar_norm_quant_enabled(hidden_states.device)
        or hidden_states.dtype != torch.bfloat16
        or hidden_states.requires_grad
    ):
        return None

    m, k = hidden_states.shape
    max_rows = _MAX_DECODE_ROWS
    if m <= 0 or m > max_rows or k <= 0 or k > _MAX_HIDDEN or k % 128 != 0:
        return None
    if (
        hidden_states.stride(1) != 1
        or hidden_states.stride(0) % 8 != 0
        or hidden_states.data_ptr() % 16 != 0
    ):
        return None

    RMSResNorm = _get_rms_norm_cls()
    if not isinstance(norm, RMSResNorm):
        return None
    weight = norm.weight.data
    if (
        not weight.is_cuda
        or weight.device != hidden_states.device
        or weight.dtype != torch.bfloat16
        or weight.ndim != 1
        or weight.shape[0] != k
        or weight.stride(0) != 1
        or weight.data_ptr() % 16 != 0
        or weight.requires_grad
    ):
        return None

    if residual is not None and not _valid_bf16_2d(
        residual, m, k, hidden_states.device
    ):
        return None

    scale_ue8m0 = _select_fp8_quant_mode(consumer, m, k, enable_fusion)
    if scale_ue8m0 is None:
        return None

    needs_bf16 = bool(getattr(consumer, "needs_quantized_bf16_input", False))
    return {
        "mode": "lamport",
        "scale_ue8m0": scale_ue8m0,
        "needs_bf16": needs_bf16,
        "residual_is_sharded": False,
    }


def lamport_fused_ar_res_norm_quant(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
    return_bf16: bool,
    scale_ue8m0: bool,
    plus_one: bool = False,
    cluster_mode: Optional[int] = None,
    use_pdl: Optional[bool] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    if _EXT is None or not lamport_fused_ar_is_ready():
        raise RuntimeError("Lamport fused AR workspace is not initialized")
    cm = 0 if cluster_mode is None else int(cluster_mode)
    pdl = True if use_pdl is None else bool(use_pdl)
    return _EXT.lamport_fused_ar_res_norm_quant_op(
        hidden_states,
        residual,
        weight,
        float(eps),
        bool(return_bf16),
        bool(scale_ue8m0),
        bool(plus_one),
        cm,
        pdl,
    )


def run_lamport_fused_ar_norm_quant(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
    plan: Dict[str, Any],
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    return lamport_fused_ar_res_norm_quant(
        hidden_states,
        residual,
        weight,
        eps,
        bool(plan["needs_bf16"]),
        bool(plan["scale_ue8m0"]),
        False,
    )
