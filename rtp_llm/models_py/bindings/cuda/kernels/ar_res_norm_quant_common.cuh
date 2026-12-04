#pragma once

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
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <tuple>

namespace rtp_llm {
namespace ar_norm_quant_detail {

__device__ __forceinline__ int4 ar_ld_nc_i4(const int4* p) {
    int4 r; asm volatile("ld.global.nc.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r;
}
__device__ __forceinline__ int4 ar_ld_gl_i4(const int4* p) {
    int4 r; asm volatile("ld.global.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r;
}
__device__ __forceinline__ void ar_st_gl_i4(int4* p, const int4& v) {
    asm volatile("st.global.v4.s32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
template <int W, bool IS_SUM> __device__ __forceinline__ float GroupReduce(float v) {
#pragma unroll
    for (int off = W >> 1; off >= 1; off >>= 1) {
        const float o = __shfl_xor_sync(0xffffffffu, v, off);
        v = IS_SUM ? (v + o) : fmaxf(v, o);
    }
    return v;
}
__device__ __forceinline__ float2 fmul2_rn(float2 a, float2 b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return __fmul2_rn(a, b);
#else
    return make_float2(a.x * b.x, a.y * b.y);
#endif
}
__device__ __forceinline__ void add_res_and_sum_sq(
    const float2 acc[4], __nv_bfloat16* residual_row_ptr, bool has_residual, float2 res_f2[4], float& sum_sq) {
    int4* r_ptr = reinterpret_cast<int4*>(residual_row_ptr);
    __nv_bfloat162 r_bf2[4]{}, res_bf2[4];
    if (has_residual) { const int4 rv = ar_ld_gl_i4(r_ptr); std::memcpy(r_bf2, &rv, sizeof(r_bf2)); }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 rf = has_residual ? __bfloat1622float2(r_bf2[p]) : make_float2(0.0f, 0.0f);
        res_f2[p] = make_float2(acc[p].x + rf.x, acc[p].y + rf.y);
        res_bf2[p] = __float22bfloat162_rn(res_f2[p]);
        sum_sq = fmaf(res_f2[p].x, res_f2[p].x, fmaf(res_f2[p].y, res_f2[p].y, sum_sq));
    }
    int4 out_r; std::memcpy(&out_r, res_bf2, sizeof(out_r)); ar_st_gl_i4(r_ptr, out_r);
}
__device__ __forceinline__ void rms_norm_absmax(
    const float2 res_f2[4], const __nv_bfloat162 w_bf2[4], float rstd, float w_bias, float quant_eps,
    int64_t r, int64_t stride_bf16_row, int col_off, __nv_bfloat16* output_bf16, float2 y_f2[4], float& local_absmax) {
    __nv_bfloat162 y_bf2[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const float2 w2 = __bfloat1622float2(w_bf2[p]);
        y_bf2[p] = __float22bfloat162_rn(make_float2(res_f2[p].x * rstd * (w2.x + w_bias), res_f2[p].y * rstd * (w2.y + w_bias)));
        y_f2[p] = __bfloat1622float2(y_bf2[p]);
        local_absmax = fmaxf(local_absmax, fmaxf(fabsf(y_f2[p].x), fabsf(y_f2[p].y)));
    }
    if (output_bf16) {
        int4 ob; std::memcpy(&ob, y_bf2, sizeof(ob));
        ar_st_gl_i4(reinterpret_cast<int4*>(output_bf16 + r * stride_bf16_row + col_off), ob);
    }
}
__device__ __forceinline__ float compute_ue8m0_scale(float local_absmax, uint32_t& exp_b) {
    const uint32_t s_bits = __float_as_uint(fmaxf(local_absmax * (1.0f / 448.0f), 1e-10f));
    exp_b = min(254u, ((s_bits >> 23) & 0xFFu) + ((s_bits & 0x7FFFFFu) != 0u));
    return __uint_as_float((254u - exp_b) << 23);
}
__device__ __forceinline__ uint64_t quantize_fp8x2_pack(const float2 y_f2[4], float y_scale) {
    __nv_fp8x2_storage_t out_fp8x2[4];
    const float2 ys2 = {y_scale, y_scale};
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 q2 = fmul2_rn(y_f2[p], ys2);
        q2.x = fminf(fmaxf(q2.x, -448.0f), 448.0f); q2.y = fminf(fmaxf(q2.y, -448.0f), 448.0f);
        out_fp8x2[p] = __nv_cvt_float2_to_fp8x2(q2, __NV_SATFINITE, __NV_E4M3);
    }
    uint64_t qv; std::memcpy(&qv, out_fp8x2, sizeof(qv)); return qv;
}

inline uint64_t local_boot_hash() {
    for (const char* path : {"/proc/sys/kernel/random/boot_id", "/etc/machine-id"}) {
        if (std::FILE* fp = std::fopen(path, "rb")) {
            char buf[128]{}; const size_t n = std::fread(buf, 1, sizeof(buf), fp); std::fclose(fp);
            uint64_t h = 14695981039346656037ull;
            for (size_t i = 0; i < n && buf[i] && buf[i] != '\n' && buf[i] != '\r'; ++i)
                h = (h ^ static_cast<unsigned char>(buf[i])) * 1099511628211ull;
            if (n) return h ? h : 1ull;
        }
    }
    return 0;
}
inline uint64_t local_instance_id() {
    static std::mutex mu; static pid_t cached_pid = -1; static uint64_t cached_id = 0;
    std::lock_guard<std::mutex> lock(mu);
    const pid_t pid = getpid();
    if (cached_id == 0 || cached_pid != pid) {
        std::random_device rd;
        const uint64_t v = ((uint64_t(rd()) << 32) ^ rd()) ^ (uint64_t(pid) * 0x9e3779b97f4a7c15ull);
        cached_id = v ? v : 1ull; cached_pid = pid;
    }
    return cached_id;
}
inline void validate_ar_norm_quant_args(
    const at::Tensor& h, const std::optional<at::Tensor>& res, const at::Tensor& w, int64_t M, int64_t K, int64_t max_hidden, const char* tag) {
    TORCH_CHECK(h.is_cuda() && h.scalar_type() == at::ScalarType::BFloat16 && h.dim() == 2 && K > 0 && K <= max_hidden
                    && (K % 128 == 0) && h.stride(1) == 1 && (h.stride(0) % 8 == 0) && (M == 0 || reinterpret_cast<uintptr_t>(h.data_ptr()) % 16 == 0)
                    && w.is_cuda() && w.device() == h.device() && w.scalar_type() == at::ScalarType::BFloat16
                    && w.dim() == 1 && w.size(0) == K && w.stride(0) == 1 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
                tag, ": invalid hidden_states or weight");
    if (res.has_value()) {
        const auto& r = res.value();
        TORCH_CHECK(r.is_cuda() && r.device() == h.device() && r.scalar_type() == at::ScalarType::BFloat16 && r.dim() == 2
                        && r.size(0) == M && r.size(1) == K && r.stride(1) == 1 && (r.stride(0) % 8 == 0) && (M == 0 || reinterpret_cast<uintptr_t>(r.data_ptr()) % 16 == 0),
                    tag, ": invalid residual");
    }
}
template <int MAX_TP, typename StateT, typename FreeFn>
inline void cleanup_ar_state_locked(std::shared_ptr<StateT>& st, FreeFn&& free_local) {
    if (!st) return;
    int prev_dev = -1; (void)cudaGetDevice(&prev_dev);
    if (st->device_id >= 0) (void)cudaSetDevice(st->device_id);
    for (int r = 0; r < MAX_TP; ++r) {
        if (st->peer_opened_ipc[r] && st->peer_ws[r]) {
            (void)cudaIpcCloseMemHandle(st->peer_ws[r]); st->peer_ws[r] = nullptr; st->peer_opened_ipc[r] = false;
        }
    }
    free_local(*st);
    if (prev_dev >= 0 && prev_dev != st->device_id) (void)cudaSetDevice(prev_dev);
    st.reset();
}
template <typename StateT, typename PktT>
inline bool open_or_map_peer_ipc(StateT& st, const PktT& pkt, int r, pid_t self_pid, uint64_t self_inst, uint64_t self_boot) {
    if (pkt.boot_hash && self_boot && pkt.boot_hash != self_boot) return false;
    if (static_cast<int>(pkt.device_id) != st.device_id) {
        int can = 0;
        if (cudaDeviceCanAccessPeer(&can, st.device_id, static_cast<int>(pkt.device_id)) != cudaSuccess || !can) { (void)cudaGetLastError(); return false; }
        const cudaError_t pe = cudaDeviceEnablePeerAccess(static_cast<int>(pkt.device_id), 0);
        if (pe != cudaSuccess && pe != cudaErrorPeerAccessAlreadyEnabled) { (void)cudaGetLastError(); return false; }
        (void)cudaGetLastError();
    }
    if (pkt.instance_id && pkt.instance_id == self_inst && pkt.boot_hash == self_boot && static_cast<pid_t>(pkt.pid) == self_pid) {
        st.peer_ws[r] = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(pkt.raw_ptr));
    } else {
        void* rp = nullptr;
        if (cudaIpcOpenMemHandle(&rp, pkt.ipc_handle, cudaIpcMemLazyEnablePeerAccess) != cudaSuccess || !rp) { (void)cudaGetLastError(); return false; }
        st.peer_ws[r] = static_cast<uint8_t*>(rp); st.peer_opened_ipc[r] = true;
    }
    return true;
}
inline std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> alloc_ar_norm_quant_outputs(
    const at::Tensor& h, const std::optional<at::Tensor>& res, int64_t M, int64_t K, int ngroups,
    bool return_bf16, bool scale_ue8m0, bool zero_pad_scales, at::Tensor& scales_s, int64_t& aligned_M) {
    const int scale_cols = (ngroups + 3) / 4, scale_dim = scale_ue8m0 ? scale_cols : ngroups;
    aligned_M = (M + 3) / 4 * 4;
    const auto s_dt = scale_ue8m0 ? at::ScalarType::Int : at::ScalarType::Float;
    at::Tensor y_fp8 = at::empty({M, K}, h.options().dtype(at::ScalarType::Float8_e4m3fn));
    scales_s = (zero_pad_scales && scale_ue8m0 && (ngroups % 4 != 0))
                   ? at::zeros({scale_dim, aligned_M}, h.options().dtype(s_dt))
                   : at::empty({scale_dim, aligned_M}, h.options().dtype(s_dt));
    at::Tensor scales = scales_s.as_strided({M, scale_dim}, {1, M > 0 ? aligned_M : 1});
    std::optional<at::Tensor> y_bf16 = return_bf16 ? std::make_optional(at::empty({M, K}, h.options().dtype(at::ScalarType::BFloat16))) : std::nullopt;
    at::Tensor r_out = res.has_value() ? res.value() : at::empty({M, K}, h.options().dtype(at::ScalarType::BFloat16));
    return std::make_tuple(y_fp8, scales, y_bf16, r_out);
}

}  // namespace ar_norm_quant_detail
}  // namespace rtp_llm
