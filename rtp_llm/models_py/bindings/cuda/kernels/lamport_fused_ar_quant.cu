#include "rtp_llm/models_py/bindings/cuda/kernels/lamport_fused_ar_quant.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/ar_res_norm_quant_common.cuh"

namespace rtp_llm {

namespace {

using namespace ar_norm_quant_detail;

constexpr int kMaxTp         = 8;
constexpr int kNumBufs       = 3;
constexpr int kMaxDecodeRows = 128;
constexpr int kMaxHidden     = 8192;

struct LamportHandlePacket {
    cudaIpcMemHandle_t ipc_handle;
    uintptr_t          raw_ptr;
    size_t             slot_stride_bytes;
    uint64_t           instance_id;
    uint64_t           boot_hash;
    pid_t              pid;
    int                device_id;
    int                tp_rank;
    int                tp_size;
};

struct LamportState {
    uint8_t*                     local_ws{nullptr};
    int32_t*                     local_ctrl{nullptr};
    std::array<uint8_t*, kMaxTp> peer_ws{};
    std::array<bool, kMaxTp>     peer_opened_ipc{};
    size_t                       slot_stride_bytes{0};
    int                          device_id{-1}, tp_rank{-1}, tp_size{0}, sm_count{1}, max_tokens{0}, max_hidden{0};
    bool                         connected{false};
};

struct LamportLaunchArgs {
    uint8_t* peer_ws[kMaxTp];
    int32_t* ctrl;
    size_t   slot_stride_bytes;
    int      my_rank;
};

std::mutex                       g_mu;
std::shared_ptr<LamportState>    g_pending, g_active;
std::atomic<const LamportState*> g_fast{nullptr};

void cleanup_locked(std::shared_ptr<LamportState>& st) {
    cleanup_ar_state_locked<kMaxTp>(st, [](LamportState& s) {
        if (s.local_ws) (void)cudaFree(s.local_ws);
        if (s.local_ctrl) (void)cudaFree(s.local_ctrl);
    });
}

const LamportState* ready_state() {
    const LamportState* s = g_fast.load(std::memory_order_acquire);
    return (s && s->connected) ? s : nullptr;
}

__global__ void fill_neg_zero_u32_kernel(uint32_t* dst, size_t count_u32) {
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count_u32;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        dst[i] = 0x80008000u;
    }
}

__device__ __forceinline__ int4 ld_vol_i4(const int4* p) {
    int4 r; asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r;
}
__device__ __forceinline__ int2 ld_cg_i2(const int32_t* p) {
    int2 r; asm volatile("ld.global.cg.v2.s32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r;
}
__device__ __forceinline__ void st_cg_i4(int4* p, const int4& v) {
    asm volatile("st.global.cg.v4.s32 [%0], {%1,%2,%3,%4};" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}
__device__ __forceinline__ void st_cg_ctrl(int32_t* ctrl, int next_flag, int next_clear) {
    asm volatile("st.global.cg.v2.s32 [%0], {%1,%2};" :: "l"(ctrl), "r"(next_flag), "r"(next_clear));
    asm volatile("st.global.cg.s32 [%0], %1;" :: "l"(ctrl + 16), "r"(0));
}
__device__ __forceinline__ int4 rm_nz(int4 v) {
    auto fix = [](uint32_t u) -> uint32_t {
        const uint32_t m = u ^ 0x80008000u;
        return u ^ (~(((m & 0x7FFF7FFFu) + 0x7FFF7FFFu) | m) & 0x80008000u);
    };
    return make_int4(fix(v.x), fix(v.y), fix(v.z), fix(v.w));
}
__device__ __forceinline__ bool has_nz(const int4& v) {
    const uint32_t w[4] = {uint32_t(v.x), uint32_t(v.y), uint32_t(v.z), uint32_t(v.w)};
    uint32_t any = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) { const uint32_t z = w[i] ^ 0x80008000u; any |= ((z - 0x00010001u) & ~z); }
    return (any & 0x80008000u) != 0u;
}

template <int TP_SIZE>
__device__ __forceinline__ void lamport_push(const LamportLaunchArgs& args, size_t flag_off, int64_t tot_vec, int64_t vec_off, const int4& val) {
    if constexpr (TP_SIZE > 1) {
#pragma unroll
        for (int k = 1; k < TP_SIZE; ++k) {
            const int dst = (args.my_rank + k) % TP_SIZE, s = (args.my_rank < dst) ? args.my_rank : (args.my_rank - 1);
            ar_st_gl_i4(reinterpret_cast<int4*>(args.peer_ws[dst] + flag_off) + (static_cast<int64_t>(s) * tot_vec + vec_off), val);
        }
    }
}

template <int TP_SIZE>
__device__ __forceinline__ void lamport_poll_and_res(
    const LamportLaunchArgs& args, size_t flag_off, int64_t tot_vec, int64_t vec_off, const int4& local_h,
    __nv_bfloat16* residual_row_ptr, bool has_residual, float2 res_f2[4], float& sum_sq) {
    float2 acc[4];
    __nv_bfloat162 l_bf2[4];
    std::memcpy(l_bf2, &local_h, sizeof(l_bf2));
#pragma unroll
    for (int p = 0; p < 4; ++p) acc[p] = __bfloat1622float2(l_bf2[p]);
    constexpr int kPeers = TP_SIZE - 1;
    if constexpr (kPeers > 0) {
        const int4* local_in = reinterpret_cast<const int4*>(args.peer_ws[args.my_rank] + flag_off);
        int4 peer_vals[kPeers > 0 ? kPeers : 1];
        for (uint32_t done = 0u; done != ((1u << kPeers) - 1u);) {
#pragma unroll
            for (int s = 0; s < kPeers; ++s) {
                if ((done & (1u << s)) == 0u) {
                    const int4 pv = ld_vol_i4(local_in + (static_cast<int64_t>(s) * tot_vec + vec_off));
                    if (!has_nz(pv)) { peer_vals[s] = pv; done |= (1u << s); }
                }
            }
        }
#pragma unroll
        for (int s = 0; s < kPeers; ++s) {
            __nv_bfloat162 p_bf2[4];
            std::memcpy(p_bf2, &peer_vals[s], sizeof(p_bf2));
#pragma unroll
            for (int p = 0; p < 4; ++p) { const float2 pf = __bfloat1622float2(p_bf2[p]); acc[p].x += pf.x; acc[p].y += pf.y; }
        }
    }
    add_res_and_sum_sq(acc, residual_row_ptr, has_residual, res_f2, sum_sq);
}

template <bool SCALE_UE8M0>
__device__ __forceinline__ void lamport_norm_quant_store(
    const float2 res_f2[4], const __nv_bfloat162 w_bf2[4], float rstd, float w_bias, float quant_eps,
    int64_t r, int group_idx, int lane16, int64_t aligned_M, int64_t stride_q_row, int64_t stride_bf16_row,
    int col_off, c10::Float8_e4m3fn* output_q, void* output_s, __nv_bfloat16* output_bf16) {
    float2 y_f2[4];
    float  local_absmax = quant_eps;
    rms_norm_absmax(res_f2, w_bf2, rstd, w_bias, quant_eps, r, stride_bf16_row, col_off, output_bf16, y_f2, local_absmax);
    local_absmax = GroupReduce<16, false>(local_absmax);
    float y_scale;
    if constexpr (SCALE_UE8M0) {
        uint32_t exp_b;
        y_scale = compute_ue8m0_scale(local_absmax, exp_b);
        if (lane16 == 0)
            reinterpret_cast<uint8_t*>(static_cast<uint32_t*>(output_s) + static_cast<int64_t>(group_idx >> 2) * aligned_M + r)[group_idx & 3] = static_cast<uint8_t>(exp_b);
    } else {
        const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
        y_scale           = 1.0f / s_inv;
        if (lane16 == 0) static_cast<float*>(output_s)[static_cast<int64_t>(group_idx) * aligned_M + r] = s_inv;
    }
    *reinterpret_cast<uint64_t*>(output_q + r * stride_q_row + col_off) = quantize_fp8x2_pack(y_f2, y_scale);
}

template <int TP_SIZE, bool SCALE_UE8M0, bool USE_PDL>
__global__ void __launch_bounds__(512) lamport_generic_i4_kernel(
    const LamportLaunchArgs args, const __nv_bfloat16* __restrict__ hidden_states, __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight, c10::Float8_e4m3fn* __restrict__ output_q, void* __restrict__ output_s,
    __nv_bfloat16* __restrict__ output_bf16, int64_t M, int H, int ngroups, int64_t stride_h_row, int64_t stride_r_row,
    int64_t stride_q_row, int64_t stride_bf16_row, int64_t aligned_M, float inv_K, float eps, float quant_eps, float w_bias, bool has_residual) {
    constexpr int kNumWarps = 16, kGroupsPerPass = 32, kPeers = TP_SIZE - 1;
    const int H_i4 = H >> 3, warp_idx = threadIdx.x >> 5, lane = threadIdx.x & 31, lane16 = lane & 15, base_group = warp_idx * 2 + (lane >> 4);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if constexpr (USE_PDL) cudaGridDependencySynchronize();
#endif
    const int2 ctrl_meta = ld_cg_i2(args.ctrl);
    const int flag_val = ctrl_meta.x, clear_i4_cnt = ctrl_meta.y;
    const size_t flag_off = static_cast<size_t>(flag_val) * args.slot_stride_bytes;
    const int64_t tot_i4 = M * H_i4;
    int4 w_pass[2]{}; bool valid_pass[2]{false, false}; int col_pass[2]{0, 0};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int g = p * kGroupsPerPass + base_group;
        if (g < ngroups) { valid_pass[p] = true; col_pass[p] = g * 128 + lane16 * 8; w_pass[p] = ar_ld_nc_i4(reinterpret_cast<const int4*>(weight + col_pass[p])); }
    }
    if constexpr (kPeers > 0) {
        for (int64_t r = blockIdx.x; r < M; r += gridDim.x) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                if (valid_pass[p])
                    lamport_push<TP_SIZE>(args, flag_off, tot_i4, r * H_i4 + (col_pass[p] >> 3),
                                          rm_nz(ar_ld_nc_i4(reinterpret_cast<const int4*>(hidden_states + r * stride_h_row + col_pass[p]))));
            }
        }
        if (clear_i4_cnt > 0) {
            const int4 nz = make_int4(int(0x80008000u), int(0x80008000u), int(0x80008000u), int(0x80008000u));
            int4* clr = reinterpret_cast<int4*>(args.peer_ws[args.my_rank] + static_cast<size_t>((flag_val + 2) % 3) * args.slot_stride_bytes);
            for (int c = int(blockIdx.x) * 512 + int(threadIdx.x); c < clear_i4_cnt; c += int(gridDim.x) * 512) st_cg_i4(clr + c, nz);
        }
    }
    __shared__ float s_warp[2][kNumWarps];
    int row_iter = 0;
    for (int64_t r = blockIdx.x; r < M; r += gridDim.x, ++row_iter) {
        const int sb = row_iter & 1; float2 res_f2[2][4]; float sum_sq = 0.0f;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            if (!valid_pass[p]) continue;
            const int col_off = col_pass[p];
            lamport_poll_and_res<TP_SIZE>(args, flag_off, tot_i4, r * H_i4 + (col_off >> 3),
                rm_nz(ar_ld_nc_i4(reinterpret_cast<const int4*>(hidden_states + r * stride_h_row + col_off))),
                residual + r * stride_r_row + col_off, has_residual, res_f2[p], sum_sq);
        }
        const float warp_sq = GroupReduce<32, true>(sum_sq);
        if (lane == 0) s_warp[sb][warp_idx] = warp_sq;
        __syncthreads();
        const float rstd = rsqrtf(fmaf(__shfl_sync(0xffffffffu, GroupReduce<16, true>(lane < kNumWarps ? s_warp[sb][lane] : 0.0f), 0), inv_K, eps));
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            if (!valid_pass[p]) continue;
            __nv_bfloat162 w_bf2[4]; std::memcpy(w_bf2, &w_pass[p], sizeof(w_bf2));
            lamport_norm_quant_store<SCALE_UE8M0>(res_f2[p], w_bf2, rstd, w_bias, quant_eps, r, p * kGroupsPerPass + base_group,
                lane16, aligned_M, stride_q_row, stride_bf16_row, col_pass[p], output_q, output_s, output_bf16);
        }
    }
    if (threadIdx.x == 0 && atomicAdd(args.ctrl + 16, 1) == static_cast<int>(gridDim.x) - 1)
        st_cg_ctrl(args.ctrl, (flag_val == 2) ? 0 : (flag_val + 1), static_cast<int>(tot_i4) * kPeers);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    if constexpr (USE_PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

}  // namespace

at::Tensor lamport_create_handle(int64_t tp_rank, int64_t tp_size, int64_t device_id, int64_t max_tokens, int64_t max_hidden) {
    std::lock_guard<std::mutex> lock(g_mu);
    cleanup_locked(g_pending);
    TORCH_CHECK((tp_size == 1 || tp_size == 2 || tp_size == 4 || tp_size == 8) && tp_rank >= 0 && tp_rank < tp_size
                    && max_tokens > 0 && max_tokens <= kMaxDecodeRows && max_hidden > 0 && max_hidden <= kMaxHidden && (max_hidden % 128 == 0),
                "lamport_create_handle: invalid arguments");
    const c10::cuda::CUDAGuard guard(static_cast<int>(device_id));
    cudaDeviceProp prop{}; C10_CUDA_CHECK(cudaGetDeviceProperties(&prop, static_cast<int>(device_id)));
    const size_t raw_slot = static_cast<size_t>(std::max<int64_t>(0, tp_size - 1)) * max_tokens * max_hidden * sizeof(__nv_bfloat16);
    const size_t slot_stride = ((std::max<size_t>(raw_slot, 4096) + 4095) / 4096) * 4096, total_ws = slot_stride * kNumBufs;
    auto st = std::make_shared<LamportState>();
    st->device_id = device_id; st->tp_rank = tp_rank; st->tp_size = tp_size; st->sm_count = std::max(1, prop.multiProcessorCount);
    st->max_tokens = max_tokens; st->max_hidden = max_hidden; st->slot_stride_bytes = slot_stride;
    C10_CUDA_CHECK(cudaMalloc(&st->local_ws, total_ws)); C10_CUDA_CHECK(cudaMalloc(&st->local_ctrl, 128)); C10_CUDA_CHECK(cudaMemset(st->local_ctrl, 0, 128));
    const size_t u32_cnt = total_ws / sizeof(uint32_t);
    fill_neg_zero_u32_kernel<<<static_cast<int>(std::min<size_t>((u32_cnt + 255) / 256, 1024)), 256>>>(reinterpret_cast<uint32_t*>(st->local_ws), u32_cnt);
    C10_CUDA_KERNEL_LAUNCH_CHECK(); C10_CUDA_CHECK(cudaDeviceSynchronize());

    LamportHandlePacket pkt{};
    if (tp_size > 1) C10_CUDA_CHECK(cudaIpcGetMemHandle(&pkt.ipc_handle, st->local_ws));
    pkt.raw_ptr = reinterpret_cast<uintptr_t>(st->local_ws); pkt.slot_stride_bytes = slot_stride;
    pkt.instance_id = local_instance_id(); pkt.boot_hash = local_boot_hash(); pkt.pid = getpid();
    pkt.device_id = device_id; pkt.tp_rank = tp_rank; pkt.tp_size = tp_size;
    g_pending = std::move(st);
    auto out = at::empty({static_cast<int64_t>(sizeof(LamportHandlePacket))}, at::TensorOptions().dtype(at::kByte).device(at::kCPU));
    std::memcpy(out.data_ptr<uint8_t>(), &pkt, sizeof(LamportHandlePacket));
    return out;
}

bool lamport_connect_peers(const at::Tensor& all_pkts_cpu, int64_t tp_rank, int64_t tp_size, int64_t device_id) {
    std::lock_guard<std::mutex> lock(g_mu);
    if (!g_pending || g_pending->tp_rank != tp_rank || g_pending->tp_size != tp_size || g_pending->device_id != device_id
        || all_pkts_cpu.numel() != static_cast<int64_t>(tp_size * sizeof(LamportHandlePacket))) {
        cleanup_locked(g_pending); return false;
    }
    if (g_active) { g_fast.store(nullptr, std::memory_order_release); cleanup_locked(g_active); }
    const c10::cuda::CUDAGuard guard(static_cast<int>(device_id));
    const auto* pkts = reinterpret_cast<const LamportHandlePacket*>(all_pkts_cpu.data_ptr<uint8_t>());
    const pid_t self_pid = getpid(); const uint64_t self_inst = local_instance_id(), self_boot = local_boot_hash();
    for (int r = 0; r < tp_size; ++r) {
        const auto& pkt = pkts[r];
        if (pkt.tp_rank != r || pkt.tp_size != tp_size || pkt.slot_stride_bytes != g_pending->slot_stride_bytes) { cleanup_locked(g_pending); return false; }
        if (r == tp_rank) { g_pending->peer_ws[r] = g_pending->local_ws; continue; }
        if (!open_or_map_peer_ipc(*g_pending, pkt, r, self_pid, self_inst, self_boot)) { cleanup_locked(g_pending); return false; }
    }
    g_pending->connected = true; g_active = std::move(g_pending); g_fast.store(g_active.get(), std::memory_order_release);
    return true;
}

void lamport_destroy() {
    std::lock_guard<std::mutex> lock(g_mu);
    g_fast.store(nullptr, std::memory_order_release);
    cleanup_locked(g_active); cleanup_locked(g_pending);
}

bool lamport_is_ready() { return ready_state() != nullptr; }
int64_t lamport_tp_size() { const auto* st = ready_state(); return st ? static_cast<int64_t>(st->tp_size) : 0; }
int64_t lamport_sm_count() { const auto* st = ready_state(); return st ? static_cast<int64_t>(st->sm_count) : 0; }

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> lamport_fused_ar_res_norm_quant_cuda(
    const at::Tensor& hidden_states, const std::optional<at::Tensor>& residual, const at::Tensor& weight,
    double eps, bool return_bf16, bool scale_ue8m0, bool plus_one, int64_t cluster_mode, bool use_pdl) {
    (void)cluster_mode;
    const LamportState* st = ready_state();
    TORCH_CHECK(st != nullptr && hidden_states.dim() == 2, "lamport: uninitialized or rank != 2");
    const int64_t M = hidden_states.size(0), K = hidden_states.size(1);
    TORCH_CHECK(M >= 0 && M <= kMaxDecodeRows && M <= st->max_tokens && K <= st->max_hidden, "lamport: input exceeds workspace cap");
    validate_ar_norm_quant_args(hidden_states, residual, weight, M, K, kMaxHidden, "lamport");

    const c10::cuda::CUDAGuard guard(hidden_states.device());
    const int H = K, ngroups = H / 128;
    at::Tensor scales_s;
    int64_t aligned_M = 0;
    auto outs = alloc_ar_norm_quant_outputs(hidden_states, residual, M, K, ngroups, return_bf16, scale_ue8m0, true, scales_s, aligned_M);
    at::Tensor& y_fp8 = std::get<0>(outs); auto& y_bf16 = std::get<2>(outs); at::Tensor& r_out = std::get<3>(outs);

    if (M > 0) {
        LamportLaunchArgs args{}; for (int i = 0; i < st->tp_size; ++i) args.peer_ws[i] = st->peer_ws[i];
        args.ctrl = st->local_ctrl; args.slot_stride_bytes = st->slot_stride_bytes; args.my_rank = st->tp_rank;
        const int grid_x = static_cast<int>(std::min<int64_t>(M, std::max(1, std::min(st->sm_count, 64))));
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        auto run = [&](auto tp_t, auto ue8_t, auto pdl_t) {
            auto kfn = lamport_generic_i4_kernel<decltype(tp_t)::value, decltype(ue8_t)::value, decltype(pdl_t)::value>;
            const auto* hp = reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr());
            auto* rp = reinterpret_cast<__nv_bfloat16*>(r_out.data_ptr());
            const auto* wp = reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr());
            auto* qp = static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr());
            auto* bp = return_bf16 ? reinterpret_cast<__nv_bfloat16*>(y_bf16->data_ptr()) : nullptr;
            const int64_t sb = return_bf16 ? y_bf16->stride(0) : 0;
            if constexpr (decltype(pdl_t)::value) {
                cudaLaunchAttribute attr{}; attr.id = cudaLaunchAttributeProgrammaticStreamSerialization; attr.val.programmaticStreamSerializationAllowed = 1;
                cudaLaunchConfig_t cfg{dim3(grid_x, 1, 1), dim3(512, 1, 1), 0, stream, &attr, 1};
                C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kfn, args, hp, rp, wp, qp, scales_s.data_ptr(), bp, M, H, ngroups,
                    hidden_states.stride(0), r_out.stride(0), y_fp8.stride(0), sb, aligned_M, 1.0f / H, float(eps), 1e-4f, plus_one ? 1.0f : 0.0f, residual.has_value()));
            } else {
                kfn<<<grid_x, 512, 0, stream>>>(args, hp, rp, wp, qp, scales_s.data_ptr(), bp, M, H, ngroups,
                    hidden_states.stride(0), r_out.stride(0), y_fp8.stride(0), sb, aligned_M, 1.0f / H, float(eps), 1e-4f, plus_one ? 1.0f : 0.0f, residual.has_value());
                C10_CUDA_KERNEL_LAUNCH_CHECK();
            }
        };
        auto dp = [&](auto tp_t, auto u_t) { use_pdl ? run(tp_t, u_t, std::true_type{}) : run(tp_t, u_t, std::false_type{}); };
        auto du = [&](auto tp_t) { scale_ue8m0 ? dp(tp_t, std::true_type{}) : dp(tp_t, std::false_type{}); };
        if (st->tp_size == 1) du(std::integral_constant<int, 1>{});
        else if (st->tp_size == 2) du(std::integral_constant<int, 2>{});
        else if (st->tp_size == 4) du(std::integral_constant<int, 4>{});
        else du(std::integral_constant<int, 8>{});
    }
    return outs;
}

}  // namespace rtp_llm
