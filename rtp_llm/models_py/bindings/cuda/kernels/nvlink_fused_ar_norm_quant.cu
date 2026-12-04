#include "rtp_llm/models_py/bindings/cuda/kernels/nvlink_fused_ar_norm_quant.h"
#include "rtp_llm/models_py/bindings/cuda/kernels/ar_res_norm_quant_common.cuh"

namespace rtp_llm {
namespace {

using namespace ar_norm_quant_detail;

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
};

struct NvlinkWorkspaceState {
    uint8_t*                           local_ws{nullptr};
    std::array<uint8_t*, kNvlinkMaxTp> peer_ws{};
    std::array<bool, kNvlinkMaxTp>     peer_opened_ipc{};
    int                                device_id{-1}, tp_rank{-1}, tp_size{0}, sm_count{1};
    bool                               connected{false};
};

std::mutex                               g_state_mu;
std::shared_ptr<NvlinkWorkspaceState>    g_pending_state, g_active_state;
std::atomic<const NvlinkWorkspaceState*> g_fast_state{nullptr};

void cleanupStateLocked(std::shared_ptr<NvlinkWorkspaceState>& state) {
    cleanup_ar_state_locked<kNvlinkMaxTp>(state, [](NvlinkWorkspaceState& s) {
        if (s.local_ws) (void)cudaFree(s.local_ws);
    });
}

const NvlinkWorkspaceState* getReadyState() {
    const NvlinkWorkspaceState* s = g_fast_state.load(std::memory_order_acquire);
    return (s && s->connected) ? s : nullptr;
}

NvlinkPeerPtrs makePeerPtrs(const NvlinkWorkspaceState* s) {
    NvlinkPeerPtrs p;
    for (int i = 0; i < s->tp_size; ++i) p.base[i] = s->peer_ws[i];
    p.my_rank = s->tp_rank;
    return p;
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint64_t v; asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory"); return v;
#else
    const uint64_t v = *reinterpret_cast<const volatile uint64_t*>(ptr); __threadfence_system(); return v;
#endif
}
__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u64 [%0], %1;" : : "l"(ptr), "l"(val) : "memory");
#else
    __threadfence_system(); *reinterpret_cast<volatile uint64_t*>(ptr) = val;
#endif
}
__device__ __forceinline__ void st_global_i2(int2* ptr, const int2& v) {
    asm volatile("st.global.v2.s32 [%0], {%1, %2};" :: "l"(ptr), "r"(v.x), "r"(v.y));
}
template<int TP_SIZE> __device__ __forceinline__ void wait_slot_consumed(const NvlinkCtrlBlock* lc, int ch, int slot, uint64_t seq) {
    if (threadIdx.x < TP_SIZE) while (ld_acquire_sys_u64(&lc->consumed[ch][slot][threadIdx.x]) < seq) {}
    __syncthreads();
}
__device__ __forceinline__ bool is_last_cta_barrier(uint32_t* cnt_ptr) {
    __threadfence_system(); __syncthreads();
    __shared__ int s_last;
    if (threadIdx.x == 0) s_last = ((gridDim.x > 1u ? atomicInc(cnt_ptr, gridDim.x - 1u) : 0u) == gridDim.x - 1u) ? 1 : 0;
    __syncthreads();
    return s_last != 0;
}
template<int TP_SIZE> __device__ __forceinline__ void signal_slot_ready_and_wait(
    const NvlinkPeerPtrs& peers, NvlinkCtrlBlock* lc, int ch, int slot, uint64_t seq) {
    if (is_last_cta_barrier(&lc->arrive_cnt[ch]) && threadIdx.x < TP_SIZE)
        st_release_sys_u64(&reinterpret_cast<NvlinkCtrlBlock*>(peers.base[threadIdx.x] + kCtrlOffset)->ready[ch][slot][peers.my_rank], seq);
    if (threadIdx.x < TP_SIZE) while (ld_acquire_sys_u64(&lc->ready[ch][slot][threadIdx.x]) < seq) {}
    __syncthreads();
}
template<int TP_SIZE> __device__ __forceinline__ void release_slot_consumed(
    const NvlinkPeerPtrs& peers, NvlinkCtrlBlock* lc, int ch, int slot, uint64_t seq, bool update_step) {
    if (is_last_cta_barrier(&lc->depart_cnt[ch])) {
        if (threadIdx.x < TP_SIZE)
            st_release_sys_u64(&reinterpret_cast<NvlinkCtrlBlock*>(peers.base[threadIdx.x] + kCtrlOffset)->consumed[ch][slot][peers.my_rank], seq + uint64_t(kNvlinkSlots));
        if (update_step && threadIdx.x == 0) lc->d_step[ch] = seq;
    }
}

template<int TP_SIZE, bool SCALE_UE8M0>
__global__ void __launch_bounds__(1024)
    nvlink_fused_ar_res_norm_quant_kernel(const NvlinkPeerPtrs peers, const __nv_bfloat16* __restrict__ hidden_states,
                                          __nv_bfloat16* __restrict__ residual, const __nv_bfloat16* __restrict__ weight,
                                          c10::Float8_e4m3fn* __restrict__ output_q, void* __restrict__ output_s,
                                          __nv_bfloat16* __restrict__ output_bf16, const int64_t M, const int H,
                                          const int64_t stride_h_row, const int64_t stride_r_row,
                                          const int64_t stride_q_row, const int64_t stride_bf16_row,
                                          const int64_t aligned_M, const float inv_K, const int ngroups,
                                          const int scale_cols, const float eps, const float quant_eps,
                                          const float w_bias, const bool has_residual) {
    constexpr int  kNumWarps  = 32;
    auto*          local_ctrl = reinterpret_cast<NvlinkCtrlBlock*>(peers.base[peers.my_rank] + kCtrlOffset);
    const uint64_t seq        = local_ctrl->d_step[0] + 1ull;
    const int      slot       = static_cast<int>((seq - 1ull) & static_cast<uint64_t>(kNvlinkSlots - 1));
    const size_t   slot_off   = kCh0Offset + static_cast<size_t>(slot) * kNvlinkMaxDecodeRows * kNvlinkMaxHidden * sizeof(__nv_bfloat16);

    wait_slot_consumed<TP_SIZE>(local_ctrl, 0, slot, seq);
    auto*         local_ch0   = reinterpret_cast<__nv_bfloat16*>(peers.base[peers.my_rank] + slot_off);
    const int64_t cta_id      = blockIdx.x, grid_cnt = gridDim.x;
    const int     warp_idx    = threadIdx.x >> 5, lane_in_warp = threadIdx.x & 31;
    const int     lane16      = lane_in_warp & 15, group_idx = warp_idx * 2 + (lane_in_warp >> 4);
    const bool    valid_group = group_idx < ngroups;
    const int64_t col_off     = static_cast<int64_t>(group_idx) * 128 + static_cast<int64_t>(lane16) * 8;

    for (int64_t r = cta_id; r < M; r += grid_cnt) {
        if (valid_group) {
            ar_st_gl_i4(reinterpret_cast<int4*>(local_ch0 + r * H + col_off),
                        ar_ld_nc_i4(reinterpret_cast<const int4*>(hidden_states + r * stride_h_row + col_off)));
        }
    }
    signal_slot_ready_and_wait<TP_SIZE>(peers, local_ctrl, 0, slot, seq);

    __shared__ float                    smem_reduce[kNumWarps];
    [[maybe_unused]] __shared__ uint8_t s_exp[kNvlinkMaxGroups + 4];
    if constexpr (SCALE_UE8M0) {
        if (threadIdx.x < static_cast<unsigned>(kNvlinkMaxGroups + 4)) s_exp[threadIdx.x] = 0;
        __syncthreads();
    }
    __nv_bfloat162 w_bf2[4]{};
    if (valid_group) {
        const int4 w_i4 = ar_ld_nc_i4(reinterpret_cast<const int4*>(weight + col_off));
        std::memcpy(w_bf2, &w_i4, sizeof(w_bf2));
    }

    for (int64_t r = cta_id; r < M; r += grid_cnt) {
        float2 res_f2[4];
        float  sum_sq = 0.0f;
        if (valid_group) {
            float2 acc[4]{};
#pragma unroll
            for (int peer = 0; peer < TP_SIZE; ++peer) {
                const int4     p_i4 = ar_ld_gl_i4(reinterpret_cast<const int4*>(
                    reinterpret_cast<const __nv_bfloat16*>(peers.base[peer] + slot_off) + r * H + col_off));
                __nv_bfloat162 p_bf2[4];
                std::memcpy(p_bf2, &p_i4, sizeof(p_bf2));
#pragma unroll
                for (int p = 0; p < 4; ++p) { const float2 pf = __bfloat1622float2(p_bf2[p]); acc[p].x += pf.x; acc[p].y += pf.y; }
            }
            add_res_and_sum_sq(acc, residual + r * stride_r_row + col_off, has_residual, res_f2, sum_sq);
        }
        sum_sq = GroupReduce<32, true>(sum_sq);
        if (lane_in_warp == 0) smem_reduce[warp_idx] = sum_sq;
        __syncthreads();
        const float rstd = rsqrtf(fmaf(GroupReduce<32, true>(smem_reduce[lane_in_warp]), inv_K, eps));

        float2 y_f2[4]{};
        float  y_scale = 0.0f, local_absmax = quant_eps;
        if (valid_group)
            rms_norm_absmax(res_f2, w_bf2, rstd, w_bias, quant_eps, r, stride_bf16_row, col_off, output_bf16, y_f2, local_absmax);
        local_absmax = GroupReduce<16, false>(local_absmax);
        if (valid_group) {
            if constexpr (SCALE_UE8M0) {
                uint32_t exp_biased;
                y_scale = compute_ue8m0_scale(local_absmax, exp_biased);
                if (lane16 == 0) s_exp[group_idx] = static_cast<uint8_t>(exp_biased);
            } else {
                const float s_inv = fmaxf(local_absmax, quant_eps) / 448.0f;
                y_scale           = 1.0f / s_inv;
                if (lane16 == 0) static_cast<float*>(output_s)[static_cast<int64_t>(group_idx) * aligned_M + r] = s_inv;
            }
        }
        if constexpr (SCALE_UE8M0) {
            __syncthreads();
            if (static_cast<int>(threadIdx.x) < scale_cols) {
                const int bg = static_cast<int>(threadIdx.x) * 4;
                static_cast<uint32_t*>(output_s)[static_cast<int64_t>(threadIdx.x) * aligned_M + r] =
                    static_cast<uint32_t>(s_exp[bg]) | (static_cast<uint32_t>(s_exp[bg + 1]) << 8)
                    | (static_cast<uint32_t>(s_exp[bg + 2]) << 16) | (static_cast<uint32_t>(s_exp[bg + 3]) << 24);
            }
            if (r + grid_cnt < M) __syncthreads();
        }
        if (valid_group) {
            const uint64_t qv = quantize_fp8x2_pack(y_f2, y_scale);
            int2           out_i2;
            std::memcpy(&out_i2, &qv, sizeof(out_i2));
            st_global_i2(reinterpret_cast<int2*>(output_q + r * stride_q_row + col_off), out_i2);
        }
    }
    release_slot_consumed<TP_SIZE>(peers, local_ctrl, 0, slot, seq, true);
}

template<int TP_SIZE>
__global__ void __launch_bounds__(256) nvlink_argmax_allgather_kernel(
    const NvlinkPeerPtrs peers, const int32_t* __restrict__ local_packed, int32_t* __restrict__ gathered_packed, const int B) {
    auto*          local_ctrl = reinterpret_cast<NvlinkCtrlBlock*>(peers.base[peers.my_rank] + kCtrlOffset);
    const uint64_t seq        = local_ctrl->d_step[kArgmaxCh] + 1ull;
    const int      slot       = static_cast<int>((seq - 1ull) & static_cast<uint64_t>(kNvlinkSlots - 1));
    const size_t   slot_off   = kCh1Offset + static_cast<size_t>(slot) * 2 * kNvlinkMaxArgmaxBs * sizeof(int32_t);
    wait_slot_consumed<TP_SIZE>(local_ctrl, kArgmaxCh, slot, seq);
    auto*     local_ch1 = reinterpret_cast<int32_t*>(peers.base[peers.my_rank] + slot_off);
    const int n_elems   = 2 * B;
    for (int i = threadIdx.x; i < n_elems; i += blockDim.x) local_ch1[i] = local_packed[i];
    signal_slot_ready_and_wait<TP_SIZE>(peers, local_ctrl, kArgmaxCh, slot, seq);
    for (int p = 0; p < TP_SIZE; ++p) {
        const auto* peer_ch1 = reinterpret_cast<const int32_t*>(peers.base[p] + slot_off);
        int32_t*    dst_p    = gathered_packed + static_cast<int64_t>(p) * n_elems;
        for (int i = threadIdx.x; i < n_elems; i += blockDim.x) dst_p[i] = peer_ch1[i];
    }
    release_slot_consumed<TP_SIZE>(peers, local_ctrl, kArgmaxCh, slot, seq, true);
}

}  // namespace

at::Tensor nvlink_ar_create_handle(int64_t tp_rank, int64_t tp_size, int64_t device_id) {
    TORCH_CHECK((tp_size == 2 || tp_size == 4 || tp_size == 8) && tp_rank >= 0 && tp_rank < tp_size && device_id >= 0,
                "nvlink_ar_create_handle: invalid tp/device");
    std::lock_guard<std::mutex> lock(g_state_mu);
    g_fast_state.store(nullptr, std::memory_order_release);
    cleanupStateLocked(g_active_state); cleanupStateLocked(g_pending_state);

    auto state = std::make_shared<NvlinkWorkspaceState>();
    state->device_id = device_id; state->tp_rank = tp_rank; state->tp_size = tp_size;
    int prev_dev = -1; C10_CUDA_CHECK(cudaGetDevice(&prev_dev)); C10_CUDA_CHECK(cudaSetDevice(state->device_id));
    if (cudaDeviceGetAttribute(&state->sm_count, cudaDevAttrMultiProcessorCount, state->device_id) != cudaSuccess) { state->sm_count = 1; (void)cudaGetLastError(); }
    cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&state->local_ws), kTotalWsBytes);
    if (err != cudaSuccess) { if (prev_dev >= 0 && prev_dev != state->device_id) (void)cudaSetDevice(prev_dev); TORCH_CHECK(false, "nvlink_ar_create_handle: cudaMalloc failed: ", cudaGetErrorString(err)); }
    NvlinkCtrlBlock init_ctrl{};
    for (auto& ch : init_ctrl.consumed) for (auto& s : ch) for (auto& r : s) r = static_cast<uint64_t>(kNvlinkSlots);
    C10_CUDA_CHECK(cudaMemset(state->local_ws, 0, kTotalWsBytes));
    C10_CUDA_CHECK(cudaMemcpy(state->local_ws + kCtrlOffset, &init_ctrl, sizeof(init_ctrl), cudaMemcpyHostToDevice));
    C10_CUDA_CHECK(cudaDeviceSynchronize());

    NvlinkIpcHandlePacket pkt{}; err = cudaIpcGetMemHandle(&pkt.ipc_handle, state->local_ws);
    if (prev_dev >= 0 && prev_dev != state->device_id) (void)cudaSetDevice(prev_dev);
    if (err != cudaSuccess) { cleanupStateLocked(state); TORCH_CHECK(false, "nvlink_ar: cudaIpcGetMemHandle failed"); }
    pkt.raw_ptr = reinterpret_cast<uint64_t>(state->local_ws); pkt.instance_id = local_instance_id();
    pkt.boot_hash = local_boot_hash(); pkt.pid = getpid(); pkt.device_id = device_id; pkt.tp_rank = tp_rank; pkt.tp_size = tp_size;
    g_pending_state = std::move(state);
    at::Tensor out = at::empty({static_cast<int64_t>(sizeof(NvlinkIpcHandlePacket))}, at::TensorOptions().dtype(at::ScalarType::Byte).device(at::kCPU));
    std::memcpy(out.data_ptr(), &pkt, sizeof(NvlinkIpcHandlePacket));
    return out;
}

bool nvlink_ar_connect_peers(const at::Tensor& all_handles_u8, int64_t tp_rank, int64_t tp_size, int64_t device_id) {
    TORCH_CHECK(!all_handles_u8.is_cuda() && all_handles_u8.scalar_type() == at::ScalarType::Byte && all_handles_u8.is_contiguous()
                    && all_handles_u8.numel() == tp_size * static_cast<int64_t>(sizeof(NvlinkIpcHandlePacket)),
                "nvlink_ar_connect_peers: invalid handles tensor");
    std::lock_guard<std::mutex> lock(g_state_mu);
    if (!g_pending_state || g_pending_state->tp_rank != tp_rank || g_pending_state->tp_size != tp_size || g_pending_state->device_id != device_id || !g_pending_state->local_ws) return false;
    int prev_dev = -1; (void)cudaGetDevice(&prev_dev); (void)cudaSetDevice(g_pending_state->device_id);
    const auto* pkts = reinterpret_cast<const NvlinkIpcHandlePacket*>(all_handles_u8.data_ptr<uint8_t>());
    const pid_t local_pid = getpid(); const uint64_t local_inst = local_instance_id(), local_boot = local_boot_hash();
    bool ok = true;
    for (int r = 0; r < static_cast<int>(tp_size) && ok; ++r) {
        const auto& pkt = pkts[r];
        if (pkt.tp_size != tp_size || pkt.tp_rank != r || pkt.raw_ptr == 0) { ok = false; break; }
        if (r == g_pending_state->tp_rank) { g_pending_state->peer_ws[r] = g_pending_state->local_ws; continue; }
        if (!open_or_map_peer_ipc(*g_pending_state, pkt, r, local_pid, local_inst, local_boot)) { ok = false; break; }
    }
    if (prev_dev >= 0 && prev_dev != g_pending_state->device_id) (void)cudaSetDevice(prev_dev);
    if (!ok) { cleanupStateLocked(g_pending_state); return false; }
    g_pending_state->connected = true; g_active_state = std::move(g_pending_state); g_fast_state.store(g_active_state.get(), std::memory_order_release);
    return true;
}

void nvlink_ar_destroy() {
    std::lock_guard<std::mutex> lock(g_state_mu);
    g_fast_state.store(nullptr, std::memory_order_release);
    cleanupStateLocked(g_active_state); cleanupStateLocked(g_pending_state);
}

bool nvlink_ar_is_ready() { return getReadyState() != nullptr; }

std::tuple<at::Tensor, at::Tensor, std::optional<at::Tensor>, at::Tensor> nvlink_fused_ar_res_norm_quant_cuda(
    const at::Tensor& hidden_states, const std::optional<at::Tensor>& residual, const at::Tensor& weight,
    double eps, bool return_bf16, bool scale_ue8m0, bool plus_one) {
    const NvlinkWorkspaceState* state = getReadyState();
    TORCH_CHECK(state != nullptr && hidden_states.dim() == 2, "nvlink_fused_ar: workspace uninitialized or rank != 2");
    const int64_t M = hidden_states.size(0), K = hidden_states.size(1);
    TORCH_CHECK(M <= kNvlinkMaxDecodeRows, "nvlink_fused_ar: M exceeds 1-shot cap");
    validate_ar_norm_quant_args(hidden_states, residual, weight, M, K, kNvlinkMaxHidden, "nvlink_fused_ar");

    const c10::cuda::CUDAGuard device_guard(hidden_states.device());
    const int H = K, ngroups = H / 128, scale_cols = (ngroups + 3) / 4;
    at::Tensor scales_s;
    int64_t aligned_M = 0;
    auto outs = alloc_ar_norm_quant_outputs(hidden_states, residual, M, K, ngroups, return_bf16, scale_ue8m0, false, scales_s, aligned_M);
    at::Tensor& y_fp8 = std::get<0>(outs); auto& y_bf16 = std::get<2>(outs); at::Tensor& r_out = std::get<3>(outs);

    if (M > 0) {
        const NvlinkPeerPtrs peers = makePeerPtrs(state);
        const unsigned int grid_x = std::min<int64_t>(M, std::max(1, std::min(state->sm_count, 64)));
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        auto launch = [&](auto tp_t, auto ue8_t) {
            nvlink_fused_ar_res_norm_quant_kernel<decltype(tp_t)::value, decltype(ue8_t)::value><<<grid_x, 1024, 0, stream>>>(
                peers, reinterpret_cast<const __nv_bfloat16*>(hidden_states.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(r_out.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(weight.data_ptr()),
                static_cast<c10::Float8_e4m3fn*>(y_fp8.data_ptr()), scales_s.data_ptr(),
                return_bf16 ? reinterpret_cast<__nv_bfloat16*>(y_bf16->data_ptr()) : nullptr, M, H,
                hidden_states.stride(0), r_out.stride(0), y_fp8.stride(0), return_bf16 ? y_bf16->stride(0) : 0,
                aligned_M, 1.0f / H, ngroups, scale_cols, float(eps), 1e-4f, plus_one ? 1.0f : 0.0f, residual.has_value());
            C10_CUDA_KERNEL_LAUNCH_CHECK();
        };
        auto run_ue8 = [&](auto tp_t) { scale_ue8m0 ? launch(tp_t, std::true_type{}) : launch(tp_t, std::false_type{}); };
        if (state->tp_size == 2) run_ue8(std::integral_constant<int, 2>{});
        else if (state->tp_size == 4) run_ue8(std::integral_constant<int, 4>{});
        else run_ue8(std::integral_constant<int, 8>{});
    }
    return outs;
}

bool nvlink_ipc_argmax_gather_impl(const int32_t* local_packed, int32_t* gathered_packed, int64_t batch_size, int64_t tp_size, cudaStream_t stream) {
    const NvlinkWorkspaceState* state = getReadyState();
    if (!state || state->tp_size != tp_size || !local_packed || !gathered_packed || batch_size <= 0 || batch_size > kNvlinkMaxArgmaxBs) return false;
    const NvlinkPeerPtrs peers = makePeerPtrs(state);
    const int B = batch_size, threads = std::min(256, std::max(32, ((2 * B + 31) / 32) * 32));
    if (tp_size == 2) nvlink_argmax_allgather_kernel<2><<<1, threads, 0, stream>>>(peers, local_packed, gathered_packed, B);
    else if (tp_size == 4) nvlink_argmax_allgather_kernel<4><<<1, threads, 0, stream>>>(peers, local_packed, gathered_packed, B);
    else if (tp_size == 8) nvlink_argmax_allgather_kernel<8><<<1, threads, 0, stream>>>(peers, local_packed, gathered_packed, B);
    else return false;
    return cudaGetLastError() == cudaSuccess;
}

at::Tensor nvlink_argmax_allgather_cuda(const at::Tensor& packed_local, const std::optional<at::Tensor>& packed_gathered) {
    const NvlinkWorkspaceState* state = getReadyState();
    TORCH_CHECK(state != nullptr && packed_local.is_cuda() && packed_local.scalar_type() == at::ScalarType::Int
                    && packed_local.dim() == 2 && packed_local.size(0) == 2 && packed_local.is_contiguous(),
                "nvlink_argmax_allgather: invalid workspace or packed_local");
    const int64_t B = packed_local.size(1), tp_size = state->tp_size;
    TORCH_CHECK(B > 0 && B <= kNvlinkMaxArgmaxBs, "nvlink_argmax_allgather: invalid batch size");
    at::Tensor out = packed_gathered.has_value() ? packed_gathered.value() : at::empty({tp_size * 2, B}, packed_local.options());
    if (packed_gathered.has_value()) {
        TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::ScalarType::Int && out.dim() == 2 && out.size(0) == tp_size * 2
                        && out.size(1) == B && out.is_contiguous() && out.device() == packed_local.device(),
                    "nvlink_argmax_allgather: invalid packed_gathered");
    }
    const c10::cuda::CUDAGuard device_guard(packed_local.device());
    TORCH_CHECK(nvlink_ipc_argmax_gather_impl(packed_local.data_ptr<int32_t>(), out.data_ptr<int32_t>(), B, tp_size,
                                              at::cuda::getCurrentCUDAStream().stream()),
                "nvlink_argmax_allgather: kernel launch failed");
    return out;
}

}  // namespace rtp_llm
