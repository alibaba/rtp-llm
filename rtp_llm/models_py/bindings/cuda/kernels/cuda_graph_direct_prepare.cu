#include "rtp_llm/models_py/bindings/cuda/kernels/cuda_graph_direct_prepare.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <algorithm>
#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {
namespace cuda_graph_direct_kernels {
namespace {

__global__ void advanceDraftInputKernel(const int32_t* __restrict__ in_seq, int32_t* __restrict__ out_seq, int64_t sn,
                                        const int32_t* __restrict__ in_pos, int32_t* __restrict__ out_pos, int64_t pn) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < sn) out_seq[idx] = in_seq[idx] + 1;
    if (in_pos && out_pos && idx < pn) out_pos[idx] = in_pos[idx] + 1;
}
template<typename VecT>
__device__ __forceinline__ void copyZeroPadVec(int64_t tid, int64_t stride, const void* src, void* dst, int64_t live, int64_t cap, VecT zero) {
    const auto* s = static_cast<const VecT*>(src); auto* d = static_cast<VecT*>(dst);
    for (int64_t i = tid; i < cap; i += stride) d[i] = (i < live && s) ? s[i] : zero;
}
__device__ __forceinline__ void copyZeroPaddedBytesDevice(int64_t tid, int64_t stride, const void* src, void* dst, int64_t lb, int64_t cb) {
    if (!dst || cb <= 0) return;
    const uintptr_t m = reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst) | static_cast<uintptr_t>(lb) | static_cast<uintptr_t>(cb);
    if ((m & 15) == 0) copyZeroPadVec<uint4>(tid, stride, src, dst, lb >> 4, cb >> 4, make_uint4(0U, 0U, 0U, 0U));
    else if ((m & 3) == 0) copyZeroPadVec<uint32_t>(tid, stride, src, dst, lb >> 2, cb >> 2, 0U);
    else copyZeroPadVec<uint8_t>(tid, stride, src, dst, lb, cb, uint8_t{0});
}
__device__ __forceinline__ void copyCommonStep0AndBtKv(int64_t tid, int64_t stride, int32_t bs, const void* sh, void* dh, int64_t lb, int64_t cb,
                                                      int32_t nbt, const DirectDecodeStep0BlockTableDesc* bts, int32_t nkv, const DirectStep0KvOffsetTargetDesc* kvs) {
    copyZeroPaddedBytesDevice(tid, stride, sh, dh, lb, cb);
    for (int32_t k = 0; k < nbt; ++k) {
        const auto& bt = bts[k]; const int64_t tot = static_cast<int64_t>(bt.dst_rows) * bt.dst_cols;
        for (int64_t idx = tid; idx < tot; idx += stride) {
            const int32_t r = static_cast<int32_t>(idx / bt.dst_cols), c = static_cast<int32_t>(idx - static_cast<int64_t>(r) * bt.dst_cols);
            bt.dst_ptr[idx] = (r < bs && c < bt.src_cols && bt.src_ptr) ? bt.src_ptr[static_cast<int64_t>(r) * bt.src_row_stride + c] : 0;
        }
    }
    for (int32_t j = 0; j < nkv; ++j) {
        const auto& kt = kvs[j]; const auto& bt = bts[kt.block_table_idx]; const int64_t tot = static_cast<int64_t>(kt.dst_rows) * kt.dst_cols;
        for (int64_t idx = tid; idx < tot; idx += stride) {
            const int32_t r = static_cast<int32_t>(idx / kt.dst_cols), c = static_cast<int32_t>(idx - static_cast<int64_t>(r) * kt.dst_cols);
            const int32_t bid = (r < bs && c < bt.src_cols && bt.src_ptr) ? bt.src_ptr[static_cast<int64_t>(r) * bt.src_row_stride + c] : 0;
            const int64_t rb = static_cast<int64_t>(r) * 2 * kt.dst_cols + c;
            kt.dst_ptr[rb] = bid * 2; kt.dst_ptr[rb + kt.dst_cols] = bid * 2 + 1;
        }
    }
}

__global__ void prepareDecodeStep0GraphInputsKernel(DirectDecodeStep0GraphInputsParams p) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x, stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int32_t bs = p.batch_size;
    for (int64_t i = tid; i < p.cap_input_ids; i += stride) p.dst_input_ids[i] = (i < bs) ? p.src_tokens[i] : 0;
    if (p.dst_pos_ids && p.cap_pos_ids > 0) for (int64_t i = tid; i < p.cap_pos_ids; i += stride) p.dst_pos_ids[i] = (i < p.live_pos_ids && p.src_pos_ids) ? p.src_pos_ids[i] : 0;
    for (int64_t i = tid; i < p.cap_seq_plus_1; i += stride) p.dst_seq_plus_1[i] = (i < bs) ? (p.src_seq_lens[i] + 1) : 1;
    for (int32_t t = 0; t < p.num_seq_targets; ++t) {
        const auto& tg = p.seq_targets[t];
        for (int64_t i = tid; i < tg.cg_n; i += stride)
            tg.ptr[i] = tg.is_rope_buf ? ((i < bs && p.src_seq_lens[i] > 0) ? p.src_seq_lens[i] : 0) : ((i < bs) ? (p.src_seq_lens[i] + 1) : 1);
    }
    copyCommonStep0AndBtKv(tid, stride, bs, p.src_hiddens, p.dst_hiddens, p.live_hiddens_bytes, p.cap_hiddens_bytes, p.num_block_tables, p.block_tables, p.num_kv_offset_targets, p.kv_offset_targets);
}

__global__ void prepareMultiTokenGraphInputsKernel(DirectMultiTokenGraphInputsParams p) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x, stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    const int32_t bs = p.batch_size, tb = p.tokens_per_bs, pad_seq = p.is_draft_extend ? 0 : tb;
    const int64_t live_tok = static_cast<int64_t>(bs) * tb;
    if (p.dst_input_ids && p.cap_input_ids > 0) for (int64_t i = tid; i < p.cap_input_ids; i += stride) p.dst_input_ids[i] = (i < live_tok) ? p.src_tokens[i] : 0;
    if (p.dst_pos_ids && p.cap_pos_ids > 0) for (int64_t i = tid; i < p.cap_pos_ids; i += stride) p.dst_pos_ids[i] = (i < p.live_pos_ids && p.src_pos_ids) ? p.src_pos_ids[i] : 0;
    for (int64_t i = tid; i < p.cap_bs; i += stride) {
        p.dst_prefix_lengths[i] = (i < bs) ? p.src_prefix_lengths[i] : 0;
        p.dst_input_lengths[i] = p.is_draft_extend ? ((i < bs) ? tb : 0) : tb;
    }
    for (int64_t i = tid; i < static_cast<int64_t>(p.cap_bs) + 1; i += stride)
        p.dst_cu_seqlens[i] = (p.is_draft_extend && i > bs) ? static_cast<int32_t>(live_tok) : static_cast<int32_t>(i * tb);
    if (p.dst_seq_plus_1) for (int64_t i = tid; i < p.cap_bs; i += stride)
        p.dst_seq_plus_1[i] = (i < bs) ? (p.src_seq_plus_1 ? p.src_seq_plus_1[i] : (p.src_prefix_lengths[i] + 1)) : tb;
    if (p.dst_lm_output_indexes && p.cap_lm_output_indexes > 0)
        for (int64_t i = tid; i < p.cap_lm_output_indexes; i += stride) p.dst_lm_output_indexes[i] = (i < bs && p.src_lm_output_indexes) ? p.src_lm_output_indexes[i] : 0;
    for (int32_t t = 0; t < p.num_seq_targets; ++t)
        for (int64_t i = tid; i < p.seq_targets[t].cg_n; i += stride) p.seq_targets[t].ptr[i] = (i < bs) ? (p.src_prefix_lengths[i] + tb) : pad_seq;
    copyCommonStep0AndBtKv(tid, stride, bs, p.src_hiddens, p.dst_hiddens, p.live_hiddens_bytes, p.cap_hiddens_bytes, p.num_block_tables, p.block_tables, p.num_kv_offset_targets, p.kv_offset_targets);
    if (p.has_linear_replay) {
        for (int64_t i = tid; i < p.cap_bs; i += stride) {
            bool l = i < bs;
            p.dst_lr_slot_ids[i] = l ? p.src_lr_slot_ids[i] : -1;
            p.dst_lr_prev_accept_lengths[i] = l ? p.src_lr_prev_accept_lengths[i] : 0;
            p.dst_lr_history_valid_lengths[i] = l ? p.src_lr_history_valid_lengths[i] : 0;
            p.dst_lr_history_log_banks[i] = l ? p.src_lr_history_log_banks[i] : 0;
            p.dst_lr_init_kinds[i] = l ? p.src_lr_init_kinds[i] : 0;
            p.dst_lr_anchor_processed_lengths[i] = l ? p.src_lr_anchor_processed_lengths[i] : 0;
        }
        for (int64_t idx = tid; idx < static_cast<int64_t>(p.linear_replay_groups) * p.cap_bs; idx += stride) {
            int32_t g = static_cast<int32_t>(idx / p.cap_bs), c = static_cast<int32_t>(idx - static_cast<int64_t>(g) * p.cap_bs);
            bool l = c < bs;
            p.dst_lr_active_block_ids[static_cast<int64_t>(g) * p.dst_lr_active_row_stride + c] = l ? p.src_lr_active_block_ids[static_cast<int64_t>(g) * p.src_lr_active_row_stride + c] : -1;
            p.dst_lr_state_read_block_ids[static_cast<int64_t>(g) * p.dst_lr_state_read_row_stride + c] = l ? p.src_lr_state_read_block_ids[static_cast<int64_t>(g) * p.src_lr_state_read_row_stride + c] : -1;
        }
    }
    if (blockIdx.x == 0 && p.dst_cu_kv_seqlens && p.cap_bs > 0) {
        __shared__ int32_t ws[8], carry;
        if (threadIdx.x == 0) { carry = 0; p.dst_cu_kv_seqlens[0] = 0; }
        __syncthreads();
        const int32_t lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
        auto scan = [&](int32_t v, int w) { for (int32_t o = 1; o < w; o <<= 1) { int32_t n = __shfl_up_sync(0xffffffffu, v, o); if (lane >= o) v += n; } return v; };
        for (int32_t base = 0; base < bs; base += static_cast<int32_t>(blockDim.x)) {
            int32_t idx = base + static_cast<int32_t>(threadIdx.x), val = scan((idx < bs) ? (p.src_prefix_lengths[idx] + tb) : 0, 32);
            if (lane == 31) ws[wid] = val;
            __syncthreads();
            if (wid == 0) { int32_t s = scan((lane < 8) ? ws[lane] : 0, 8); if (lane < 8) ws[lane] = s; }
            __syncthreads();
            if (idx < bs) p.dst_cu_kv_seqlens[idx + 1] = carry + (wid > 0 ? ws[wid - 1] : 0) + val;
            __syncthreads();
            if (threadIdx.x == 0) carry += ws[7];
            __syncthreads();
        }
        for (int32_t i = bs + static_cast<int32_t>(threadIdx.x); i < p.cap_bs; i += static_cast<int32_t>(blockDim.x))
            p.dst_cu_kv_seqlens[i + 1] = p.is_draft_extend ? carry : (carry + (i + 1 - bs) * tb);
    }
}

int64_t validateCommonTargets(int32_t min_seq, int32_t bt_min, int32_t kv_min, const void* sh, void* dh, int64_t lb, int64_t cb,
                              int32_t ns, const DirectDecodeStep0SeqTargetDesc* seqs, int32_t nb, const DirectDecodeStep0BlockTableDesc* bts,
                              int32_t nk, const DirectStep0KvOffsetTargetDesc* kvs, const char* op) {
    RTP_LLM_CHECK_WITH_INFO(ns >= 0 && ns <= kMaxDirectDecodeStep0SeqTargets && nb >= 0 && nb <= kMaxDirectDecodeStep0BlockTables
                                && nk >= 0 && nk <= kMaxDirectDecodeStep0SeqTargets, "%s invalid target counts", op);
    int64_t mw = 0;
    for (int32_t t = 0; t < ns; ++t) { RTP_LLM_CHECK_WITH_INFO(seqs[t].ptr && seqs[t].cg_n >= min_seq, "%s invalid seq %d", op, t); mw = std::max<int64_t>(mw, seqs[t].cg_n); }
    if (dh && cb > 0) {
        RTP_LLM_CHECK_WITH_INFO(lb >= 0 && lb <= cb, "%s hiddens out of range", op);
        uintptr_t m = reinterpret_cast<uintptr_t>(sh) | reinterpret_cast<uintptr_t>(dh) | static_cast<uintptr_t>(lb) | static_cast<uintptr_t>(cb);
        mw = std::max(mw, (m & 15) == 0 ? (cb >> 4) : (m & 3) == 0 ? (cb >> 2) : cb);
    }
    for (int32_t k = 0; k < nb; ++k) {
        RTP_LLM_CHECK_WITH_INFO(bts[k].dst_ptr && bts[k].dst_rows >= bt_min && bts[k].dst_cols > 0 && bts[k].src_cols >= 0, "%s invalid bt %d", op, k);
        mw = std::max<int64_t>(mw, static_cast<int64_t>(bts[k].dst_rows) * bts[k].dst_cols);
    }
    for (int32_t j = 0; j < nk; ++j) {
        RTP_LLM_CHECK_WITH_INFO(kvs[j].dst_ptr && kvs[j].block_table_idx >= 0 && kvs[j].block_table_idx < nb
                                && kvs[j].dst_rows >= kv_min && kvs[j].dst_cols == bts[kvs[j].block_table_idx].dst_cols && kvs[j].dst_cols > 0, "%s invalid kv %d", op, j);
        mw = std::max<int64_t>(mw, static_cast<int64_t>(kvs[j].dst_rows) * kvs[j].dst_cols);
    }
    return mw;
}

template<typename KernelFn, typename ParamsT>
void launchDirectKernel(KernelFn fn, const ParamsT& p, int64_t max_work, const at::Device& device, const char* name) {
    const int32_t blocks = static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>((max_work + 255) / 256, 512)));
    c10::cuda::CUDAGuard guard(device);
    fn<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream(device.index()).stream()>>>(p);
    const auto err = cudaGetLastError();
    TORCH_CHECK(err == cudaSuccess, name, " failed: ", cudaGetErrorString(err));
}

}  // namespace

void invokeAdvanceDraftInput(const torch::Tensor& in_seq_len, const torch::Tensor& in_pos, torch::Tensor& out_seq_len, torch::Tensor& out_pos) {
    RTP_LLM_CHECK_WITH_INFO(in_seq_len.defined() && in_seq_len.is_cuda() && in_seq_len.scalar_type() == torch::kInt32 && in_seq_len.is_contiguous(),
                            "in_seq_len must be contiguous CUDA int32");
    const int64_t seq_n = in_seq_len.numel(), pos_n = (in_pos.defined() && in_pos.numel() > 0) ? in_pos.numel() : 0, total = std::max(seq_n, pos_n);
    if (total == 0) return;
    const auto dev = in_seq_len.device(); c10::cuda::CUDAGuard guard(dev);
    advanceDraftInputKernel<<<static_cast<int32_t>((total + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream(dev.index()).stream()>>>(
        in_seq_len.data_ptr<int32_t>(), out_seq_len.data_ptr<int32_t>(), seq_n,
        pos_n ? in_pos.data_ptr<int32_t>() : nullptr, pos_n ? out_pos.data_ptr<int32_t>() : nullptr, pos_n);
}

void invokePrepareDecodeStep0GraphInputs(const DirectDecodeStep0GraphInputsParams& p, const at::Device& device) {
    RTP_LLM_CHECK_WITH_INFO(p.batch_size > 0 && p.src_tokens && p.dst_input_ids && p.cap_input_ids >= p.batch_size
                            && p.src_seq_lens && p.dst_seq_plus_1 && p.cap_seq_plus_1 >= p.batch_size, "step0 invalid buffers");
    int64_t mw = std::max<int64_t>(p.cap_input_ids, p.cap_seq_plus_1);
    if (p.dst_pos_ids && p.cap_pos_ids > 0) mw = std::max<int64_t>(mw, p.cap_pos_ids);
    mw = std::max(mw, validateCommonTargets(p.batch_size, p.batch_size, p.batch_size, p.src_hiddens, p.dst_hiddens,
                                            p.live_hiddens_bytes, p.cap_hiddens_bytes, p.num_seq_targets, p.seq_targets,
                                            p.num_block_tables, p.block_tables, p.num_kv_offset_targets, p.kv_offset_targets, "step0"));
    launchDirectKernel(prepareDecodeStep0GraphInputsKernel, p, mw, device, "prepareDecodeStep0GraphInputsKernel");
}

void invokePrepareMultiTokenGraphInputs(const DirectMultiTokenGraphInputsParams& p, const at::Device& device) {
    const int64_t live_tok = static_cast<int64_t>(p.batch_size) * p.tokens_per_bs;
    RTP_LLM_CHECK_WITH_INFO(p.batch_size > 0 && p.tokens_per_bs > 0 && p.cap_bs >= p.batch_size && p.src_tokens && p.dst_input_ids
                            && p.cap_input_ids >= live_tok && p.src_prefix_lengths && p.dst_prefix_lengths && p.dst_input_lengths
                            && p.dst_cu_seqlens && p.dst_cu_kv_seqlens, "multi_token invalid geometry or buffers");
    if (p.dst_lm_output_indexes && p.cap_lm_output_indexes > 0)
        RTP_LLM_CHECK_WITH_INFO(p.src_lm_output_indexes && p.cap_lm_output_indexes >= p.batch_size, "multi_token invalid lm_output_indexes");
    int64_t mw = std::max<int64_t>(p.cap_input_ids, static_cast<int64_t>(p.cap_bs) + 1);
    if (p.dst_pos_ids && p.cap_pos_ids > 0) mw = std::max<int64_t>(mw, p.cap_pos_ids);
    if (p.dst_lm_output_indexes && p.cap_lm_output_indexes > 0) mw = std::max<int64_t>(mw, p.cap_lm_output_indexes);
    mw = std::max(mw, validateCommonTargets(p.cap_bs, p.batch_size, p.cap_bs, p.src_hiddens, p.dst_hiddens,
                                            p.live_hiddens_bytes, p.cap_hiddens_bytes, p.num_seq_targets, p.seq_targets,
                                            p.num_block_tables, p.block_tables, p.num_kv_offset_targets, p.kv_offset_targets, "multi_token"));
    if (p.has_linear_replay) {
        RTP_LLM_CHECK_WITH_INFO(p.linear_replay_groups > 0 && p.src_lr_slot_ids && p.dst_lr_slot_ids && p.src_lr_prev_accept_lengths
                                && p.dst_lr_prev_accept_lengths && p.src_lr_history_valid_lengths && p.dst_lr_history_valid_lengths
                                && p.src_lr_history_log_banks && p.dst_lr_history_log_banks && p.src_lr_init_kinds && p.dst_lr_init_kinds
                                && p.src_lr_anchor_processed_lengths && p.dst_lr_anchor_processed_lengths && p.src_lr_active_block_ids
                                && p.dst_lr_active_block_ids && p.src_lr_active_row_stride >= p.batch_size && p.dst_lr_active_row_stride >= p.cap_bs
                                && p.src_lr_state_read_block_ids && p.dst_lr_state_read_block_ids
                                && p.src_lr_state_read_row_stride >= p.batch_size && p.dst_lr_state_read_row_stride >= p.cap_bs,
                                "multi_token invalid linear_replay buffers");
        mw = std::max<int64_t>(mw, static_cast<int64_t>(p.linear_replay_groups) * p.cap_bs);
    }
    launchDirectKernel(prepareMultiTokenGraphInputsKernel, p, mw, device, "prepareMultiTokenGraphInputsKernel");
}

}  // namespace cuda_graph_direct_kernels
}  // namespace rtp_llm
