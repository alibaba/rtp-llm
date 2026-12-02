#include "rtp_llm/cpp/normal_engine/speculative/MtpDevicePrepareKernels.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <mutex>

#include "rtp_llm/cpp/utils/AssertUtils.h"

namespace rtp_llm {
namespace mtp_device_kernels {

namespace {

constexpr size_t kMinScratch = 1024, kMaxScratchSlots = 64;
size_t roundUpPow2(size_t v) { size_t r = kMinScratch; while (r < v) r <<= 1; return r; }
void checkCudaErr(cudaError_t err, const char* msg) { RTP_LLM_CHECK_WITH_INFO(err == cudaSuccess, "%s: %s", msg, cudaGetErrorString(err)); }
void checkCudaTensor(const torch::Tensor& t, const char* nm, int dim = -1, int64_t min_n = 0,
                     c10::optional<torch::ScalarType> dt = c10::nullopt, const c10::Device* dev = nullptr) {
    RTP_LLM_CHECK_WITH_INFO(t.defined() && t.is_cuda() && t.is_contiguous() && t.numel() >= min_n
                                && (dim < 0 || t.dim() == dim) && (!dt || t.scalar_type() == *dt) && (!dev || t.device() == *dev),
                            "%s invalid CUDA tensor", nm);
}
void checkIntVec(const torch::Tensor& t, const char* nm, int64_t min_n = 0) {
    RTP_LLM_CHECK_WITH_INFO(t.defined() && t.is_cuda() && t.is_contiguous() && t.numel() >= min_n
                                && (t.scalar_type() == torch::kInt32 || t.scalar_type() == torch::kInt64),
                            "%s must be contiguous CUDA int32/int64", nm);
}
__device__ __forceinline__ int32_t readScalarInt(const void* ptr, bool i64) {
    return i64 ? static_cast<int32_t>(*static_cast<const int64_t*>(ptr)) : *static_cast<const int32_t*>(ptr);
}
__device__ __forceinline__ int64_t clampIdx(int64_t v, int64_t hi) { const int64_t m = v < hi ? v : hi; return m < 0 ? 0 : m; }

__global__ void mtpGatherPreviousTargetTokensKernel(const GatherTargetTokenRowDesc* __restrict__ rows,
                                                    GatherTargetTokenRowDesc single, int32_t bs, int32_t* __restrict__ out) {
    const int32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= bs) return;
    const GatherTargetTokenRowDesc r = rows ? rows[b] : single;
    if (!r.tokens_ptr || !r.len_ptr || r.cols <= 0) { out[b] = r.fallback_token; return; }
    const int64_t col = clampIdx((r.len_is_i64 ? *static_cast<const int64_t*>(r.len_ptr) : static_cast<int64_t>(*static_cast<const int32_t*>(r.len_ptr))) - 1, r.cols - 1);
    out[b] = r.tokens_is_i64 ? static_cast<int32_t>(static_cast<const int64_t*>(r.tokens_ptr)[col]) : static_cast<const int32_t*>(r.tokens_ptr)[col];
}

__global__ void mtpPrepareDecodeDraftInputKernel(const DecodeDraftRowDesc* __restrict__ rows, DecodeDraftRowDesc single,
                                                 const int32_t* __restrict__ offs, int32_t bs, int32_t factor, int32_t eff,
                                                 int32_t* __restrict__ out_tok, int32_t* __restrict__ out_seq,
                                                 int32_t* __restrict__ out_pfx, int32_t* __restrict__ out_in,
                                                 int32_t* __restrict__ out_lm, int32_t* __restrict__ out_pos) {
    const int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= bs * eff) return;
    const int32_t b = (eff == 1) ? idx : (idx / eff), d = idx - b * eff;
    const DecodeDraftRowDesc r = rows ? rows[b] : single;
    const int32_t seq = r.next_seq_len_ptr ? (readScalarInt(r.next_seq_len_ptr, r.seq_len_is_i64) - 1) : r.host_seq_len;
    if (d == 0) {
        out_tok[b] = r.propose_ptr ? readScalarInt(r.propose_ptr, r.propose_is_i64) : r.host_token;
        out_seq[b] = out_pfx[b] = seq; out_lm[b] = b;
        if (out_in) out_in[b] = r.host_input_len;
    }
    if (out_pos && factor > 0) out_pos[idx] = seq + (offs ? offs[b * factor + d] : 0);
}

__global__ void mtpExpandPositionIdsKernel(const int32_t* __restrict__ base_pos, const void* __restrict__ pfx,
                                           bool pfx_i64, const int32_t* __restrict__ offs, int32_t* __restrict__ out_pos,
                                           int32_t w, int32_t factor, int64_t total) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t d = idx % factor, rem = idx / factor, b = rem / w, step = rem - b * w;
    if (base_pos) out_pos[idx] = base_pos[b * factor + d] + static_cast<int32_t>(step);
    else {
        const int32_t base = pfx_i64 ? static_cast<int32_t>(static_cast<const int64_t*>(pfx)[b])
                                     : static_cast<const int32_t*>(pfx)[b];
        out_pos[idx] = base + (offs ? offs[b * factor + d] : 0) + static_cast<int32_t>(step);
    }
}

__global__ void mtpBuildFixedWidthDraftOutputIndexesKernel(const void* __restrict__ accept_len, bool len_i64,
                                                           int32_t bs, int32_t stride, int32_t* __restrict__ out) {
    const int32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= bs) return;
    const int64_t len = len_i64 ? static_cast<const int64_t*>(accept_len)[b] : static_cast<int64_t>(static_cast<const int32_t*>(accept_len)[b]);
    out[b] = static_cast<int32_t>(static_cast<int64_t>(b) * stride + clampIdx(len - 1, static_cast<int64_t>(stride) - 1));
}

__global__ void mtpOverlayCacheSnapshotsKernel(const CacheSnapshotOverlayDesc* __restrict__ rows, CacheSnapshotOverlayDesc single,
                                               int32_t num_rows, int32_t* __restrict__ dst_phys, int32_t ng, int32_t bs, int32_t dw,
                                               int32_t* __restrict__ dst_kern, int32_t nkg, int32_t dkw) {
    const int64_t pe = static_cast<int64_t>(ng) * dw, ke = dst_kern ? static_cast<int64_t>(nkg) * dkw : 0, re = pe + ke;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (tid >= static_cast<int64_t>(num_rows) * re) return;
    const int64_t r = tid / re, rem = tid - r * re;
    const CacheSnapshotOverlayDesc d = rows ? rows[r] : single;
    const bool ik = rem >= pe; const int64_t lr = ik ? (rem - pe) : rem, w = ik ? dkw : dw, sw = ik ? d.src_kw : d.src_w;
    const int64_t g = lr / w, c = lr - g * w, gs = ik ? (d.src_kernel_group_stride > 0 ? d.src_kernel_group_stride : sw)
                                                      : (d.src_group_stride > 0 ? d.src_group_stride : sw);
    const int32_t* sp = ik ? d.src_kernel_blocks : d.src_blocks;
    int32_t* dp = ik ? dst_kern : dst_phys;
    dp[(g * bs + d.row_b) * w + c] = (c < sw && sp) ? sp[g * gs + c] : 0;
}

__global__ void mtpGreedyAcceptKernel(const int32_t* __restrict__ draft, const int32_t* __restrict__ target,
                                      const bool* __restrict__ force, bool all_force, int32_t bs, int32_t gamma,
                                      int32_t d_col_off, int32_t d_stride, int32_t t_stride,
                                      int32_t* __restrict__ out_tok, int32_t* __restrict__ out_len,
                                      int32_t* __restrict__ out_lm, int32_t cap_lm, int32_t* __restrict__ out_di, int32_t cap_di) {
    const int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x, stride = (int64_t)gridDim.x * blockDim.x;
    const int32_t width = gamma + 1; const int64_t live = (int64_t)bs * width;
    for (int64_t b = tid; b < bs; b += stride) {
        const int32_t *dr = draft + b * d_stride + d_col_off, *tr = target + (b * width) * t_stride + (t_stride - 1);
        int32_t *orow = out_tok + b * width, *di = out_di ? (out_di + b * width) : nullptr;
        int32_t acc = 1; bool forced = all_force || (force && force[b]), matched = true;
        for (int32_t c = 0; c < width; ++c) {
            int32_t tok = 0;
            if (forced) tok = max(0, (c < gamma) ? dr[c] : tr[(int64_t)gamma * t_stride]);
            else if (matched) { int32_t t = tr[(int64_t)c * t_stride]; tok = max(0, t); if (c < gamma) { if (t == dr[c]) ++acc; else matched = false; } }
            orow[c] = tok; if (di) di[c] = tok;
        }
        out_len[b] = forced ? width : acc;
        if (out_lm) out_lm[b] = (int32_t)b * width + out_len[b] - 1;
    }
    if (out_lm && cap_lm > bs) for (int64_t i = tid + bs; i < cap_lm; i += stride) out_lm[i] = 0;
    if (out_di && cap_di > live) for (int64_t i = tid + live; i < cap_di; i += stride) out_di[i] = 0;
}

const void* stageHostSync(const void* hp, size_t bytes, const at::Device& dev, std::vector<torch::Tensor>* hold, bool sync_after) {
    cudaStream_t st = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    auto pin = torch::empty({(int64_t)bytes}, torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
    std::memcpy(pin.data_ptr(), hp, bytes);
    auto d = torch::empty({(int64_t)bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    checkCudaErr(cudaMemcpyAsync(d.data_ptr(), pin.data_ptr(), bytes, cudaMemcpyHostToDevice, st), "stageHost H2D");
    if (sync_after) checkCudaErr(cudaStreamSynchronize(st), "stageHost sync");
    if (hold) { if (!sync_after) hold->push_back(pin); hold->push_back(d); }
    return d.data_ptr();
}
const void* stageHostBuffer(const void* hp, size_t b, const at::Device& dev, MtpPinnedScratchPool* sc, std::vector<torch::Tensor>* hold) {
    return b == 0 ? nullptr : (sc ? sc->stageAndCopyAsync(hp, b, dev, hold) : stageHostSync(hp, b, dev, hold, true));
}
template<typename A, typename B>
void stageTwoBuffers(const A* a, size_t na, const B* b, size_t nb, const at::Device& dev, MtpPinnedScratchPool* sc, std::vector<torch::Tensor>* hold, const A*& oa, const B*& ob) {
    const size_t ab = na * sizeof(A), bb = nb * sizeof(B);
    if (na && nb) {
        std::vector<uint8_t> pk(ab + bb); std::memcpy(pk.data(), a, ab); std::memcpy(pk.data() + ab, b, bb);
        const auto* base = static_cast<const uint8_t*>(stageHostBuffer(pk.data(), pk.size(), dev, sc, hold));
        oa = reinterpret_cast<const A*>(base); ob = reinterpret_cast<const B*>(base + ab);
    } else if (na) oa = static_cast<const A*>(stageHostBuffer(a, ab, dev, sc, hold));
    else if (nb) ob = static_cast<const B*>(stageHostBuffer(b, bb, dev, sc, hold));
}
}  // namespace

struct MtpPinnedScratchPool::Impl {
    struct Slot {
        torch::Tensor pin, dev; cudaEvent_t ev = nullptr; int dev_idx = -1; bool rec = false;
        ~Slot() { if (ev) { (void)cudaEventDestroy(ev); ev = nullptr; } }
    };
    std::mutex mu; std::vector<std::unique_ptr<Slot>> slots; size_t cursor = 0;
    Slot* allocSlot(int dev_idx) {
        auto s = std::make_unique<Slot>(); s->dev_idx = dev_idx;
        checkCudaErr(cudaEventCreateWithFlags(&s->ev, cudaEventDisableTiming), "cudaEventCreateWithFlags");
        Slot* r = s.get(); slots.push_back(std::move(s)); return r;
    }
    void ensureCap(Slot* s, size_t bytes, const at::Device& dev) {
        size_t ab = roundUpPow2(bytes);
        if (!s->pin.defined() || (size_t)s->pin.numel() < bytes) s->pin = torch::empty({(int64_t)ab}, torch::TensorOptions().dtype(torch::kUInt8).pinned_memory(true));
        if (!s->dev.defined() || (size_t)s->dev.numel() < bytes) s->dev = torch::empty({(int64_t)ab}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
    }
    const void* stageAndCopyAsync(const void* src, size_t bytes, const at::Device& dev, std::vector<torch::Tensor>* hold) {
        if (!bytes) return nullptr;
        c10::cuda::CUDAGuard guard(dev); cudaStream_t st = at::cuda::getCurrentCUDAStream(dev.index()).stream();
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) return stageHostSync(src, bytes, dev, hold, false);
        std::lock_guard<std::mutex> lock(mu); Slot* ch = nullptr;
        for (int pass = 0; pass < 2 && !ch; ++pass) {
            for (size_t i = 0; i < slots.size(); ++i) {
                size_t idx = (cursor + i) % slots.size(); Slot* c = slots[idx].get();
                if (c->dev_idx == dev.index() && (pass || !c->rec || cudaEventQuery(c->ev) == cudaSuccess)) {
                    if (c->rec && pass) checkCudaErr(cudaEventSynchronize(c->ev), "cudaEventSynchronize");
                    c->rec = false; ch = c; cursor = (idx + 1) % slots.size(); break;
                }
            }
            if (!ch && pass == 0 && slots.size() < kMaxScratchSlots) { ch = allocSlot(dev.index()); cursor = 0; }
        }
        if (!ch) ch = allocSlot(dev.index());
        ensureCap(ch, bytes, dev); std::memcpy(ch->pin.data_ptr(), src, bytes);
        checkCudaErr(cudaMemcpyAsync(ch->dev.data_ptr(), ch->pin.data_ptr(), bytes, cudaMemcpyHostToDevice, st), "stageAndCopyAsync H2D");
        checkCudaErr(cudaEventRecord(ch->ev, st), "cudaEventRecord"); ch->rec = true;
        return ch->dev.data_ptr();
    }
    void prewarm(const at::Device& dev, size_t min_bytes, size_t slot_count) {
        if (!dev.is_cuda() || !min_bytes || !slot_count) return;
        c10::cuda::CUDAGuard guard(dev); std::lock_guard<std::mutex> lock(mu);
        size_t ex = 0, cap = std::min(slot_count, kMaxScratchSlots);
        for (const auto& s : slots) if (s->dev_idx == dev.index()) ++ex;
        while (ex < cap && slots.size() < kMaxScratchSlots) { ensureCap(allocSlot(dev.index()), min_bytes, dev); ++ex; }
    }
};
MtpPinnedScratchPool::MtpPinnedScratchPool() : impl_(std::make_unique<Impl>()) {}
MtpPinnedScratchPool::~MtpPinnedScratchPool() = default;
const void* MtpPinnedScratchPool::stageAndCopyAsync(const void* s, size_t b, const at::Device& d, std::vector<torch::Tensor>* h) { return impl_->stageAndCopyAsync(s, b, d, h); }
void MtpPinnedScratchPool::prewarm(const at::Device& d, size_t mb, size_t sc) { impl_->prewarm(d, mb, sc); }

void invokeMtpGatherPreviousTargetTokens(const std::vector<GatherTargetTokenRowDesc>& rows, torch::Tensor& out_tokens, MtpPinnedScratchPool* scratch) {
    const int32_t bs = (int32_t)rows.size(); if (!bs) return;
    checkCudaTensor(out_tokens, "out_tokens", -1, bs, torch::kInt32);
    const auto dev = out_tokens.device(); c10::cuda::CUDAGuard guard(dev); std::vector<torch::Tensor> hold;
    const auto* dr = bs == 1 ? nullptr : (const GatherTargetTokenRowDesc*)stageHostBuffer(rows.data(), rows.size() * sizeof(GatherTargetTokenRowDesc), dev, scratch, &hold);
    mtpGatherPreviousTargetTokensKernel<<<bs == 1 ? 1 : (bs + 127) / 128, bs == 1 ? 1 : 128, 0, at::cuda::getCurrentCUDAStream(dev.index()).stream()>>>(dr, rows[0], bs, out_tokens.data_ptr<int32_t>());
}

void invokeMtpPrepareDecodeDraftInput(const std::vector<DecodeDraftRowDesc>& rows, int factor, const std::vector<int32_t>* pos_offs,
                                      torch::Tensor& out_tok, torch::Tensor& out_seq, torch::Tensor& out_pfx,
                                      torch::Tensor* out_in, torch::Tensor& out_lm, torch::Tensor* out_pos, MtpPinnedScratchPool* scratch) {
    const int32_t bs = (int32_t)rows.size(); if (!bs) return;
    RTP_LLM_CHECK_WITH_INFO(out_tok.is_cuda() && out_seq.is_cuda() && out_pfx.is_cuda() && out_lm.is_cuda(), "decode draft outputs must be CUDA");
    const auto dev = out_tok.device(); c10::cuda::CUDAGuard guard(dev);
    int32_t *in_p = (out_in && out_in->defined()) ? out_in->data_ptr<int32_t>() : nullptr, *pos_p = (out_pos && out_pos->defined()) ? out_pos->data_ptr<int32_t>() : nullptr;
    const bool has_off = pos_p && pos_offs && !pos_offs->empty() && factor > 0;
    if (has_off) RTP_LLM_CHECK_WITH_INFO((int32_t)pos_offs->size() == bs * factor, "pos_offsets size mismatch");
    std::vector<torch::Tensor> hold; const DecodeDraftRowDesc* dr = nullptr; const int32_t* doff = nullptr;
    stageTwoBuffers(rows.data(), bs > 1 ? rows.size() : 0, pos_offs ? pos_offs->data() : nullptr, has_off ? pos_offs->size() : 0, dev, scratch, &hold, dr, doff);
    const int32_t eff = (pos_p && factor > 0) ? factor : 1, tot = bs * eff;
    mtpPrepareDecodeDraftInputKernel<<<(tot + 255) / 256, bs == 1 ? std::min<int32_t>(eff, 256) : 256, 0, at::cuda::getCurrentCUDAStream(dev.index()).stream()>>>(
        dr, rows[0], doff, bs, factor, eff, out_tok.data_ptr<int32_t>(), out_seq.data_ptr<int32_t>(), out_pfx.data_ptr<int32_t>(), in_p, out_lm.data_ptr<int32_t>(), pos_p);
}

void invokeMtpExpandPositionIdsFromStep0(const torch::Tensor& base_pos, int bs, int w, int f, torch::Tensor& out_pos) {
    const int64_t tot = (int64_t)bs * w * f; if (tot <= 0) return;
    checkCudaTensor(base_pos, "base_pos", -1, (int64_t)bs * f, torch::kInt32); checkCudaTensor(out_pos, "out_pos", -1, tot, torch::kInt32);
    const auto dev = out_pos.device(); c10::cuda::CUDAGuard guard(dev);
    mtpExpandPositionIdsKernel<<<(int32_t)((tot + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream(dev.index()).stream()>>>(base_pos.data_ptr<int32_t>(), nullptr, false, nullptr, out_pos.data_ptr<int32_t>(), w, f, tot);
}

void invokeMtpExpandPositionIdsFromPrefix(const torch::Tensor& pfx, const std::vector<int32_t>* offs, int w, int f, torch::Tensor& out_pos, MtpPinnedScratchPool* sc) {
    const int32_t bs = (int32_t)pfx.numel(); const int64_t tot = (int64_t)bs * w * f; if (tot <= 0) return;
    checkIntVec(pfx, "prefix_lengths"); checkCudaTensor(out_pos, "out_pos", -1, tot, torch::kInt32);
    const auto dev = out_pos.device(); c10::cuda::CUDAGuard guard(dev); const int32_t* dev_off = nullptr; std::vector<torch::Tensor> hold;
    if (offs && !offs->empty()) {
        RTP_LLM_CHECK_WITH_INFO((int32_t)offs->size() == bs * f, "pos_offsets size mismatch");
        dev_off = (const int32_t*)stageHostBuffer(offs->data(), offs->size() * sizeof(int32_t), dev, sc, &hold);
    }
    mtpExpandPositionIdsKernel<<<(int32_t)((tot + 255) / 256), 256, 0, at::cuda::getCurrentCUDAStream(dev.index()).stream()>>>(nullptr, pfx.data_ptr(), pfx.scalar_type() == torch::kInt64, dev_off, out_pos.data_ptr<int32_t>(), w, f, tot);
}

void invokeMtpBuildFixedWidthDraftOutputIndexes(const torch::Tensor& accept_len, int stride, torch::Tensor& out_idx) {
    const int32_t bs = (int32_t)accept_len.numel(); if (bs <= 0) return;
    checkIntVec(accept_len, "accept_len"); checkCudaTensor(out_idx, "out_indexes", -1, bs, torch::kInt32);
    const auto dev = out_idx.device(); c10::cuda::CUDAGuard guard(dev);
    mtpBuildFixedWidthDraftOutputIndexesKernel<<<(bs + 127) / 128, 128, 0, at::cuda::getCurrentCUDAStream(dev.index()).stream()>>>(accept_len.data_ptr(), accept_len.scalar_type() == torch::kInt64, bs, stride, out_idx.data_ptr<int32_t>());
}

void invokeMtpOverlayCacheSnapshots(const std::vector<CacheSnapshotOverlayDesc>& rows, torch::Tensor& dst_blocks, torch::Tensor* dst_kernel_blocks, MtpPinnedScratchPool* scratch) {
    const int32_t nr = (int32_t)rows.size(); if (!nr || !dst_blocks.defined() || dst_blocks.numel() == 0) return;
    checkCudaTensor(dst_blocks, "dst_blocks", 3, 1, torch::kInt32);
    const int32_t ng = dst_blocks.size(0), bs = dst_blocks.size(1), dst_w = dst_blocks.size(2);
    int32_t nkg = 0, dst_kw = 0; int32_t* kern_ptr = nullptr;
    if (dst_kernel_blocks && dst_kernel_blocks->defined() && dst_kernel_blocks->numel() > 0) {
        checkCudaTensor(*dst_kernel_blocks, "dst_kernel_blocks", 3, 1, torch::kInt32);
        nkg = dst_kernel_blocks->size(0); dst_kw = dst_kernel_blocks->size(2); kern_ptr = dst_kernel_blocks->data_ptr<int32_t>();
    }
    const auto dev = dst_blocks.device(); c10::cuda::CUDAGuard guard(dev); std::vector<torch::Tensor> hold;
    const auto* dr = nr == 1 ? nullptr : (const CacheSnapshotOverlayDesc*)stageHostBuffer(rows.data(), rows.size() * sizeof(CacheSnapshotOverlayDesc), dev, scratch, &hold);
    const int32_t blocks = (int32_t)((((int64_t)nr * ((int64_t)ng * dst_w + (int64_t)nkg * dst_kw)) + 255) / 256);
    if (blocks > 0) mtpOverlayCacheSnapshotsKernel<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream(dev.index()).stream()>>>(
        dr, rows[0], nr, dst_blocks.data_ptr<int32_t>(), ng, bs, dst_w, kern_ptr, nkg, dst_kw);
}

void invokeMtpGreedyAcceptAndPrepareDraftPrefill(const torch::Tensor& draft_token_ids, const torch::Tensor& target_token_ids,
                                                  const torch::Tensor* force_accept, bool all_force,
                                                  torch::Tensor& out_accept_tokens, torch::Tensor& out_accept_len,
                                                  int32_t* out_lm_output_indexes, int32_t cap_lm_output_indexes,
                                                  int32_t* out_draft_prefill_input_ids, int32_t cap_draft_input_ids, cudaStream_t stream) {
    checkCudaTensor(out_accept_tokens, "out_accept_tokens", 2, 0, torch::kInt32);
    RTP_LLM_CHECK_WITH_INFO(out_accept_tokens.size(1) >= 2, "out_accept_tokens cols < 2");
    const auto dev = out_accept_tokens.device();
    const int32_t bs = out_accept_tokens.size(0), width = out_accept_tokens.size(1), gamma = width - 1;
    if (bs == 0) return;
    RTP_LLM_CHECK_WITH_INFO(draft_token_ids.defined() && draft_token_ids.is_cuda() && draft_token_ids.scalar_type() == torch::kInt32
                                && draft_token_ids.dim() == 2 && draft_token_ids.device() == dev && draft_token_ids.size(0) == bs
                                && (draft_token_ids.size(1) == gamma || draft_token_ids.size(1) == width)
                                && draft_token_ids.stride(1) == 1 && draft_token_ids.stride(0) >= draft_token_ids.size(1), "invalid draft_token_ids");
    checkCudaTensor(target_token_ids, "target_token_ids", 2, 1, torch::kInt32, &dev);
    RTP_LLM_CHECK_WITH_INFO(target_token_ids.size(0) == (int64_t)bs * width && target_token_ids.size(1) >= 1, "invalid target_token_ids");
    checkCudaTensor(out_accept_len, "out_accept_len", 1, bs, torch::kInt32, &dev);
    RTP_LLM_CHECK_WITH_INFO(out_accept_len.size(0) == bs, "out_accept_len size mismatch");
    const bool* force_ptr = nullptr;
    if (force_accept && force_accept->defined()) {
        checkCudaTensor(*force_accept, "force_accept", -1, bs, torch::kBool, &dev);
        RTP_LLM_CHECK_WITH_INFO(force_accept->numel() == bs, "force_accept numel mismatch");
        force_ptr = force_accept->data_ptr<bool>();
    }
    c10::cuda::CUDAGuard guard(dev);
    const int32_t mw = std::max<int32_t>(bs, std::max<int32_t>(cap_lm_output_indexes > bs ? cap_lm_output_indexes - bs : 0, cap_draft_input_ids > bs * width ? cap_draft_input_ids - bs * width : 0));
    mtpGreedyAcceptKernel<<<std::max<int32_t>(1, (mw + 127) / 128), 128, 0, stream>>>(
        draft_token_ids.data_ptr<int32_t>(), target_token_ids.data_ptr<int32_t>(), force_ptr, all_force, bs, gamma,
        draft_token_ids.size(1) == width ? 1 : 0, draft_token_ids.stride(0), target_token_ids.size(1),
        out_accept_tokens.data_ptr<int32_t>(), out_accept_len.data_ptr<int32_t>(), out_lm_output_indexes, cap_lm_output_indexes, out_draft_prefill_input_ids, cap_draft_input_ids);
}

namespace {
template<typename CopyVecT>
__global__ void mtpDispatchDecodePrepareKernel(const DispatchStateRowDesc* __restrict__ rows, const int32_t* __restrict__ sp0, int32_t h0,
                                               const void* __restrict__ accept_len, bool accept_is_i64,
                                               const uint8_t* __restrict__ sh, uint8_t* __restrict__ dh, int32_t* __restrict__ onext, int32_t* __restrict__ oprev,
                                               int32_t stride, int64_t rb, int32_t bs, int32_t hb_cnt,
                                               const int32_t* __restrict__ sp, int32_t* __restrict__ dp, int32_t npg, int32_t sw, int32_t dw,
                                               const int32_t* __restrict__ sk, int32_t* __restrict__ dk, int32_t nkg, int32_t skw, int32_t dkw,
                                               const KvSnapshotPatchDesc* __restrict__ patches, int32_t npatch, uint64_t lmask, int64_t sbp) {
    const int32_t bid = blockIdx.x, sb = bs * hb_cnt;
    auto prev_len = [&](int32_t b) { return rows ? (rows[b].prev_seq_len_ptr ? *rows[b].prev_seq_len_ptr : rows[b].host_prev_seq_len) : (sp0 ? *sp0 : h0); };
    auto acc_len = [&](int32_t b) { return accept_is_i64 ? ((const int64_t*)accept_len)[b] : (int64_t)((const int32_t*)accept_len)[b]; };
    if (bid < sb) {
        const int32_t b = bid / hb_cnt, hb = bid - b * hb_cnt, plen = prev_len(b); const int64_t acc = acc_len(b);
        if (hb == 0 && threadIdx.x == 0) { if (oprev) oprev[b] = plen; onext[b] = plen + (int32_t)acc; }
        if (sh && dh && rb > 0) {
            const int64_t col = clampIdx(acc - 1, static_cast<int64_t>(stride) - 1), vc = rb / sizeof(CopyVecT);
            const auto* sv = (const CopyVecT*)(sh + ((int64_t)b * stride + col) * rb); auto* dv = (CopyVecT*)(dh + (int64_t)b * rb);
            for (int64_t i = (int64_t)hb * blockDim.x + threadIdx.x; i < vc; i += (int64_t)hb_cnt * blockDim.x) dv[i] = sv[i];
        }
        return;
    }
    const int32_t ki = bid - sb, pr = npg * bs; const uint8_t ik = ki >= pr;
    const int32_t gb = ik ? (ki - pr) : ki, g = gb / bs, b = gb - g * bs, s_w = ik ? skw : sw, d_w = ik ? dkw : dw;
    const int32_t* s_ptr = ik ? sk : sp; int32_t* d_ptr = ik ? dk : dp;
    if (!d_ptr || d_w <= 0) return;
    const int32_t* srow = s_ptr ? (s_ptr + (int64_t)gb * s_w) : nullptr; int32_t* drow = d_ptr + (int64_t)gb * d_w;
    for (int32_t col = threadIdx.x; col < d_w; col += blockDim.x) drow[col] = (col < s_w && srow) ? srow[col] : 0;
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (int32_t i = 0; i < npatch; ++i) if (patches[i].is_kernel == ik && patches[i].g == g && patches[i].b == b && patches[i].col >= 0 && patches[i].col < d_w) drow[patches[i].col] = patches[i].val;
    if (lmask && g < 64 && ((lmask >> g) & 1ULL) && sbp > 0) {
        const int64_t acc = acc_len(b); const int32_t pseq = prev_len(b);
        auto swp = [&](int64_t s, int64_t d) {
            if (s >= 0 && s < d_w && d >= 0 && d < d_w) {
                int32_t t = drow[s];
                drow[s]   = drow[d];
                drow[d]   = t;
            }
        };
        if (acc > 1 && pseq >= 1) {
            const int64_t cur = (int64_t)pseq - 1, nxt = cur + acc;
            if (((cur + 1) % sbp) > ((nxt + sbp - 1) % sbp)) swp((cur / sbp) + (sbp - (cur % sbp) - 1), (nxt / sbp) - 1);
            swp((cur / sbp) + acc - 1, (nxt - 1) / sbp);
        }
    }
}
}  // namespace

void invokeMtpDispatchDecodePrepare(const std::vector<DispatchStateRowDesc>& rows, const torch::Tensor& accept_len, const torch::Tensor& draft_all_hidden,
                                    int stride, torch::Tensor& out_next_seq_len, torch::Tensor& out_last_hidden, torch::Tensor* out_prev_seq_len,
                                    const torch::Tensor& src_phys, torch::Tensor& dst_phys, const torch::Tensor& src_kern, torch::Tensor* dst_kern,
                                    const std::vector<KvSnapshotPatchDesc>& patches, uint64_t linear_group_mask, int64_t seq_size_per_block,
                                    MtpPinnedScratchPool* scratch) {
    const int32_t bs = (int32_t)rows.size(); if (!bs) return;
    checkIntVec(accept_len, "accept_len", bs); checkCudaTensor(out_next_seq_len, "out_next_seq_len", -1, bs, torch::kInt32);
    int32_t* oprev = nullptr;
    if (out_prev_seq_len && out_prev_seq_len->defined()) { checkCudaTensor(*out_prev_seq_len, "out_prev_seq_len", -1, bs, torch::kInt32); oprev = out_prev_seq_len->data_ptr<int32_t>(); }
    const bool has_hid = draft_all_hidden.defined() && draft_all_hidden.numel() > 0 && out_last_hidden.defined() && out_last_hidden.numel() > 0;
    int64_t rb = 0; const uint8_t* sh = nullptr; uint8_t* dh = nullptr;
    if (has_hid) {
        checkCudaTensor(draft_all_hidden, "draft_all_hidden"); checkCudaTensor(out_last_hidden, "out_last_hidden");
        const int64_t es = draft_all_hidden.element_size(), hd = out_last_hidden.dim() >= 2 ? out_last_hidden.size(-1) : out_last_hidden.numel() / bs;
        rb = hd * es;
        RTP_LLM_CHECK_WITH_INFO(draft_all_hidden.numel() * es >= (int64_t)bs * stride * rb && out_last_hidden.numel() * es >= (int64_t)bs * rb, "hidden mismatch");
        sh = (const uint8_t*)draft_all_hidden.data_ptr(); dh = (uint8_t*)out_last_hidden.data_ptr();
    }
    auto p3d = [&](const torch::Tensor& s, torch::Tensor* d, const char* nm, int32_t& ng, int32_t& sw, int32_t& dw, const int32_t*& sp, int32_t*& dp) {
        if (!d || !d->defined() || !d->numel()) return;
        checkCudaTensor(*d, nm, 3, 1, torch::kInt32); RTP_LLM_CHECK_WITH_INFO(d->size(1) == bs, "%s batch mismatch", nm);
        ng = d->size(0); dw = d->size(2); dp = d->data_ptr<int32_t>();
        if (s.defined() && s.numel() > 0) { checkCudaTensor(s, nm, 3, 1, torch::kInt32); RTP_LLM_CHECK_WITH_INFO(s.size(0) == ng && s.size(1) == bs, "%s src/dst mismatch", nm); sw = s.size(2); sp = s.data_ptr<int32_t>(); }
    };
    int32_t npg = 0, sw = 0, dw = 0, nkg = 0, skw = 0, dkw = 0;
    const int32_t *sp = nullptr, *sk = nullptr; int32_t *dp = nullptr, *dk = nullptr;
    p3d(src_phys, &dst_phys, "phys_bt", npg, sw, dw, sp, dp); p3d(src_kern, dst_kern, "kern_bt", nkg, skw, dkw, sk, dk);
    const auto dev = out_next_seq_len.device(); c10::cuda::CUDAGuard guard(dev);
    const DispatchStateRowDesc* drows = nullptr; const KvSnapshotPatchDesc* dpatches = nullptr; std::vector<torch::Tensor> hold;
    const bool nr = bs > 1, np = (dp || dk) && !patches.empty();
    stageTwoBuffers(rows.data(), nr ? rows.size() : 0, patches.data(), np ? patches.size() : 0, dev, scratch, &hold, drows, dpatches);
    const uintptr_t bits = has_hid ? (reinterpret_cast<uintptr_t>(sh) | reinterpret_cast<uintptr_t>(dh) | rb) : 1;
    const bool a16 = has_hid && !(bits & 15), a4 = has_hid && !a16 && !(bits & 3);
    const int64_t vc = (has_hid && rb > 0) ? std::max<int64_t>(1, rb / (a16 ? 16 : (a4 ? 4 : 1))) : 0;
    const int threads = (has_hid && rb > 0) || (npg + nkg > 0) ? 256 : 1;
    const int32_t hb = (has_hid && rb > 0) ? (int32_t)std::min<int64_t>(64, (vc + threads - 1) / threads) : 1;
    auto launch = [&](auto tag) {
        mtpDispatchDecodePrepareKernel<decltype(tag)><<<bs * hb + (npg + nkg) * bs, threads, 0, at::cuda::getCurrentCUDAStream(dev.index()).stream()>>>(
            drows, nr ? nullptr : rows[0].prev_seq_len_ptr, nr ? 0 : rows[0].host_prev_seq_len, accept_len.data_ptr(), accept_len.scalar_type() == torch::kInt64,
            sh, dh, out_next_seq_len.data_ptr<int32_t>(), oprev, stride, rb, bs, hb, sp, dp, npg, sw, dw, sk, dk, nkg, skw, dkw,
            dpatches, np ? (int32_t)patches.size() : 0, linear_group_mask, seq_size_per_block);
    };
    if (a16) launch(uint4{}); else if (a4) launch(uint32_t{}); else launch(uint8_t{});
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "mtpDispatchDecodePrepareKernel failed");
}

}  // namespace mtp_device_kernels
}  // namespace rtp_llm
