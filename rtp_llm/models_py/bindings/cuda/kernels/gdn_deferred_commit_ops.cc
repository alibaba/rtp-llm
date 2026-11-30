#include "rtp_llm/models_py/bindings/cuda/kernels/gdn_deferred_commit.h"

#include "rtp_llm/cpp/utils/AssertUtils.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace rtp_llm {
namespace {

struct DtypeGroupKey {
    torch::ScalarType ssm_dtype  = torch::ScalarType::Undefined;
    torch::ScalarType val_dtype  = torch::ScalarType::Undefined;
    torch::ScalarType conv_dtype = torch::ScalarType::Undefined;

    bool operator<(const DtypeGroupKey& other) const {
        return std::tie(ssm_dtype, val_dtype, conv_dtype)
               < std::tie(other.ssm_dtype, other.val_dtype, other.conv_dtype);
    }
};

struct LayerEntry {
    int64_t           handle         = -1;
    int32_t           dev_idx        = 0;
    DtypeGroupKey     dtypes         = {};
    int32_t           H              = 0;
    int32_t           HV             = 0;
    int32_t           K              = 0;
    int32_t           V              = 0;
    int32_t           conv_dim       = 0;
    int32_t           conv_state_len = 0;
    int32_t           cap_B          = 0;
    int32_t           cap_T          = 0;
    void*             ssm_cache_ptr  = nullptr;
    int64_t           ssm_stride_blk = 0;
    void*             conv_cache_ptr = nullptr;
    int64_t           conv_stride_blk = 0;
    torch::Tensor     stash_x;
    torch::Tensor     stash_k;
    torch::Tensor     stash_v;
    torch::Tensor     stash_exp_g;
    torch::Tensor     stash_beta;
};

struct CompiledGroup {
    DtypeGroupKey dtypes              = {};
    int32_t       num_layers          = 0;
    int32_t       max_v               = 0;
    int32_t       max_hv              = 0;
    int32_t       max_k               = 0;
    int32_t       max_conv_dim        = 0;
    int32_t       max_conv_state_len  = 0;
    torch::Tensor desc_pinned;
    torch::Tensor desc_dev;
    bool          needs_upload        = false;
};

struct DeviceRegistryState {
    std::map<int64_t, LayerEntry>   layers;
    std::vector<CompiledGroup>      groups;
    bool                            dirty = true;
};

class GdnDeferredCommitRegistry {
public:
    static GdnDeferredCommitRegistry& instance() {
        static GdnDeferredCommitRegistry registry;
        return registry;
    }

    std::tuple<int64_t, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
    ensureLayerSlot(int64_t           handle,
                    const at::Tensor& ssm_cache,
                    const at::Tensor& conv_cache,
                    torch::ScalarType val_dtype,
                    int64_t           H,
                    int64_t           HV,
                    int64_t           K,
                    int64_t           V,
                    int64_t           conv_dim,
                    int64_t           conv_state_len,
                    int64_t           cap_B,
                    int64_t           cap_T) {
        RTP_LLM_CHECK_WITH_INFO(ssm_cache.defined() && ssm_cache.is_cuda() && ssm_cache.dim() == 4,
                                "ssm_cache must be 4D CUDA [N, HV, V, K]");
        RTP_LLM_CHECK_WITH_INFO(conv_cache.defined() && conv_cache.is_cuda() && conv_cache.dim() == 3,
                                "conv_cache must be 3D CUDA [N, state_len, conv_dim]");
        RTP_LLM_CHECK_WITH_INFO(ssm_cache.device() == conv_cache.device(),
                                "ssm_cache and conv_cache must reside on the same CUDA device");
        RTP_LLM_CHECK_WITH_INFO(H > 0 && HV >= H && HV % H == 0 && K > 0 && K <= 256 && V > 0 && conv_dim > 0
                                    && conv_state_len > 0 && conv_state_len <= 5 && cap_B > 0 && cap_T > 0,
                                "invalid GDN deferred layer dimensions: H=%ld HV=%ld K=%ld V=%ld conv_dim=%ld "
                                "conv_state_len=%ld cap_B=%ld cap_T=%ld",
                                H,
                                HV,
                                K,
                                V,
                                conv_dim,
                                conv_state_len,
                                cap_B,
                                cap_T);
        RTP_LLM_CHECK_WITH_INFO(ssm_cache.size(1) == HV && ssm_cache.size(2) == V && ssm_cache.size(3) == K
                                    && ssm_cache.stride(1) == V * K && ssm_cache.stride(2) == K
                                    && ssm_cache.stride(3) == 1,
                                "unexpected ssm_cache layout");
        RTP_LLM_CHECK_WITH_INFO(conv_cache.size(1) >= conv_state_len && conv_cache.size(2) == conv_dim
                                    && conv_cache.stride(1) == conv_dim && conv_cache.stride(2) == 1,
                                "unexpected conv_cache layout");

        const auto    dev      = ssm_cache.device();
        const int32_t dev_idx  = static_cast<int32_t>(dev.index());
        const auto    dtypes   = DtypeGroupKey{ssm_cache.scalar_type(), val_dtype, conv_cache.scalar_type()};
        void*         ssm_ptr  = ssm_cache.data_ptr();
        const int64_t ssm_str  = ssm_cache.stride(0);
        void*         conv_ptr = conv_cache.data_ptr();
        const int64_t conv_str = conv_cache.stride(0);

        std::lock_guard<std::mutex> lock(mutex_);
        auto&                       dev_state = devices_[dev_idx];

        if (handle >= 0) {
            auto it = dev_state.layers.find(handle);
            if (it != dev_state.layers.end()) {
                LayerEntry& e = it->second;
                const bool  same_shape =
                    (e.dtypes.ssm_dtype == dtypes.ssm_dtype && e.dtypes.val_dtype == dtypes.val_dtype
                     && e.dtypes.conv_dtype == dtypes.conv_dtype && e.H == H && e.HV == HV && e.K == K && e.V == V
                     && e.conv_dim == conv_dim && e.conv_state_len == conv_state_len);
                if (same_shape && e.cap_B >= cap_B && e.cap_T >= cap_T) {
                    if (e.ssm_cache_ptr != ssm_ptr || e.ssm_stride_blk != ssm_str || e.conv_cache_ptr != conv_ptr
                        || e.conv_stride_blk != conv_str) {
                        e.ssm_cache_ptr   = ssm_ptr;
                        e.ssm_stride_blk  = ssm_str;
                        e.conv_cache_ptr  = conv_ptr;
                        e.conv_stride_blk = conv_str;
                        dev_state.dirty   = true;
                    }
                    return {e.handle, e.stash_x, e.stash_k, e.stash_v, e.stash_exp_g, e.stash_beta};
                }
            } else {
                handle = -1;
            }
        }

        // Allocating or resizing fixed scratch tensors must never happen inside CUDA graph capture.
        c10::cuda::CUDAGuard    device_guard(dev);
        cudaStream_t            stream     = at::cuda::getCurrentCUDAStream(dev_idx).stream();
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        RTP_LLM_CHECK_WITH_INFO(
            cudaStreamGetCaptureInfo(stream, &cap_status, nullptr) == cudaSuccess
                && cap_status == cudaStreamCaptureStatusNone,
            "GDN deferred scratch buffers must be preallocated before CUDA graph capture (requested cap_B=%ld cap_T=%ld)",
            cap_B,
            cap_T);

        int32_t alloc_B = static_cast<int32_t>(cap_B);
        int32_t alloc_T = static_cast<int32_t>(cap_T);
        if (handle >= 0) {
            auto& prev = dev_state.layers.at(handle);
            alloc_B    = std::max(alloc_B, prev.cap_B);
            alloc_T    = std::max(alloc_T, prev.cap_T);
        } else {
            handle = next_handle_++;
        }

        LayerEntry entry;
        entry.handle          = handle;
        entry.dev_idx         = dev_idx;
        entry.dtypes          = dtypes;
        entry.H               = static_cast<int32_t>(H);
        entry.HV              = static_cast<int32_t>(HV);
        entry.K               = static_cast<int32_t>(K);
        entry.V               = static_cast<int32_t>(V);
        entry.conv_dim        = static_cast<int32_t>(conv_dim);
        entry.conv_state_len  = static_cast<int32_t>(conv_state_len);
        entry.cap_B           = alloc_B;
        entry.cap_T           = alloc_T;
        entry.ssm_cache_ptr   = ssm_ptr;
        entry.ssm_stride_blk  = ssm_str;
        entry.conv_cache_ptr  = conv_ptr;
        entry.conv_stride_blk = conv_str;

        const auto f32_opts  = torch::TensorOptions().dtype(torch::kFloat32).device(dev);
        const auto conv_opts = torch::TensorOptions().dtype(dtypes.conv_dtype).device(dev);
        const auto val_opts  = torch::TensorOptions().dtype(dtypes.val_dtype).device(dev);

        entry.stash_x     = torch::empty({alloc_B, alloc_T, conv_dim}, conv_opts);
        entry.stash_k     = torch::empty({alloc_B, alloc_T, H, K}, f32_opts);
        entry.stash_v     = torch::empty({alloc_B, alloc_T, HV, V}, val_opts);
        entry.stash_exp_g = torch::empty({alloc_B, alloc_T, HV}, f32_opts);
        entry.stash_beta  = torch::empty({alloc_B, alloc_T, HV}, f32_opts);

        dev_state.layers[handle] = entry;
        dev_state.dirty          = true;
        handle_to_dev_[handle]   = dev_idx;
        return {entry.handle, entry.stash_x, entry.stash_k, entry.stash_v, entry.stash_exp_g, entry.stash_beta};
    }

    void unregisterLayer(int64_t handle) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto                        hit = handle_to_dev_.find(handle);
        if (hit == handle_to_dev_.end()) {
            return;
        }
        const int32_t dev_idx = hit->second;
        handle_to_dev_.erase(hit);
        auto dit = devices_.find(dev_idx);
        if (dit != devices_.end()) {
            dit->second.layers.erase(handle);
            dit->second.dirty = true;
        }
    }

    void clearDevice(int64_t dev_idx) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto                        dit = devices_.find(static_cast<int32_t>(dev_idx));
        if (dit == devices_.end()) {
            return;
        }
        for (const auto& [h, _] : dit->second.layers) {
            handle_to_dev_.erase(h);
        }
        dit->second.layers.clear();
        dit->second.groups.clear();
        dit->second.dirty = false;
    }

    int64_t numActiveLayers(int64_t dev_idx) {
        std::lock_guard<std::mutex> lock(mutex_);
        auto                        dit = devices_.find(static_cast<int32_t>(dev_idx));
        if (dit == devices_.end()) {
            return 0;
        }
        return static_cast<int64_t>(dit->second.layers.size());
    }

    int64_t commitActive(const at::Tensor& accept_lengths,
                         const at::Tensor& seq_lengths_plus_1,
                         const at::Tensor& block_map,
                         int64_t           seq_size_per_block,
                         int64_t           min_valid_block_id,
                         bool              write_to_spec_slot,
                         bool              stochastic_round = false) {
        if (!accept_lengths.defined() || !accept_lengths.is_cuda() || accept_lengths.numel() <= 0) {
            return 0;
        }
        const int32_t dev_idx = static_cast<int32_t>(accept_lengths.device().index());
        c10::cuda::CUDAGuard device_guard(accept_lengths.device());
        cudaStream_t         stream = at::cuda::getCurrentCUDAStream(dev_idx).stream();

        std::lock_guard<std::mutex> lock(mutex_);
        auto                        dit = devices_.find(dev_idx);
        if (dit == devices_.end() || dit->second.layers.empty()) {
            return 0;
        }

        auto& dev_state = dit->second;
        if (dev_state.dirty) {
            rebuildGroupsLocked(dev_idx, dev_state);
        }

        int64_t total_layers = 0;
        for (auto& g : dev_state.groups) {
            if (g.num_layers <= 0) {
                continue;
            }
            if (g.needs_upload) {
                g.desc_dev.copy_(g.desc_pinned, /*non_blocking=*/true);
                g.needs_upload = false;
            }
            c10::cuda::CUDACachingAllocator::recordStream(
                g.desc_dev.storage().data_ptr(), at::cuda::getCurrentCUDAStream(dev_idx));
            const auto* descs_dev = reinterpret_cast<const GdnLayerCommitDesc*>(g.desc_dev.data_ptr<uint8_t>());
            invokeCommitDeferredGdnState(descs_dev,
                                         g.num_layers,
                                         g.max_v,
                                         g.max_hv,
                                         g.max_k,
                                         g.max_conv_dim,
                                         g.max_conv_state_len,
                                         g.dtypes.ssm_dtype,
                                         g.dtypes.val_dtype,
                                         g.dtypes.conv_dtype,
                                         accept_lengths,
                                         seq_lengths_plus_1,
                                         block_map,
                                         seq_size_per_block,
                                         min_valid_block_id,
                                         stream,
                                         write_to_spec_slot,
                                         stochastic_round);
            total_layers += g.num_layers;
        }
        return total_layers;
    }

private:
    static void rebuildGroupsLocked(int32_t dev_idx, DeviceRegistryState& state) {
        std::map<DtypeGroupKey, std::vector<const LayerEntry*>> grouped;
        for (const auto& [_, entry] : state.layers) {
            grouped[entry.dtypes].push_back(&entry);
        }

        state.groups.clear();
        state.groups.reserve(grouped.size());
        const auto dev         = torch::Device(torch::kCUDA, dev_idx);
        const auto pinned_opts = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU).pinned_memory(true);
        const auto dev_opts    = torch::TensorOptions().dtype(torch::kUInt8).device(dev);

        for (const auto& [key, entries] : grouped) {
            CompiledGroup                  cg;
            cg.dtypes = key;
            std::vector<GdnLayerCommitDesc> host_descs;
            host_descs.reserve(entries.size());

            for (const LayerEntry* e : entries) {
                GdnLayerCommitDesc d;
                d.ssm_cache_ptr       = e->ssm_cache_ptr;
                d.ssm_stride_block    = e->ssm_stride_blk;
                d.conv_cache_ptr      = e->conv_cache_ptr;
                d.conv_stride_block   = e->conv_stride_blk;
                d.stash_x_ptr         = e->stash_x.data_ptr();
                d.stash_k_ptr         = e->stash_k.data_ptr<float>();
                d.stash_v_ptr         = e->stash_v.data_ptr();
                d.stash_exp_g_ptr     = e->stash_exp_g.data_ptr<float>();
                d.stash_beta_ptr      = e->stash_beta.data_ptr<float>();
                d.H                   = e->H;
                d.HV                  = e->HV;
                d.K                   = e->K;
                d.V                   = e->V;
                d.conv_dim            = e->conv_dim;
                d.conv_state_len      = e->conv_state_len;
                d.cap_B               = e->cap_B;
                d.cap_T               = e->cap_T;
                d.stash_x_stride_b    = e->stash_x.stride(0);
                d.stash_x_stride_t    = e->stash_x.stride(1);
                d.stash_k_stride_b    = e->stash_k.stride(0);
                d.stash_k_stride_t    = e->stash_k.stride(1);
                d.stash_v_stride_b    = e->stash_v.stride(0);
                d.stash_v_stride_t    = e->stash_v.stride(1);
                d.stash_g_stride_b    = e->stash_exp_g.stride(0);
                d.stash_g_stride_t    = e->stash_exp_g.stride(1);
                d.stash_beta_stride_b = e->stash_beta.stride(0);
                d.stash_beta_stride_t = e->stash_beta.stride(1);
                host_descs.push_back(d);

                cg.max_v              = std::max(cg.max_v, e->V);
                cg.max_hv             = std::max(cg.max_hv, e->HV);
                cg.max_k              = std::max(cg.max_k, e->K);
                cg.max_conv_dim       = std::max(cg.max_conv_dim, e->conv_dim);
                cg.max_conv_state_len = std::max(cg.max_conv_state_len, e->conv_state_len);
            }

            cg.num_layers = static_cast<int32_t>(host_descs.size());
            const int64_t bytes = static_cast<int64_t>(host_descs.size() * sizeof(GdnLayerCommitDesc));
            cg.desc_pinned      = torch::empty({bytes}, pinned_opts);
            std::memcpy(cg.desc_pinned.data_ptr<uint8_t>(), host_descs.data(), static_cast<size_t>(bytes));
            cg.desc_dev     = torch::empty({bytes}, dev_opts);
            cg.needs_upload = true;
            state.groups.push_back(std::move(cg));
        }
        state.dirty = false;
    }

    std::mutex                             mutex_;
    std::unordered_map<int32_t, DeviceRegistryState> devices_;
    std::unordered_map<int64_t, int32_t>   handle_to_dev_;
    int64_t                                next_handle_ = 1;
};

std::tuple<int64_t, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
ensureLayerSlotOp(int64_t           handle,
                  const at::Tensor& ssm_cache,
                  const at::Tensor& conv_cache,
                  torch::ScalarType val_dtype,
                  int64_t           H,
                  int64_t           HV,
                  int64_t           K,
                  int64_t           V,
                  int64_t           conv_dim,
                  int64_t           conv_state_len,
                  int64_t           cap_B,
                  int64_t           cap_T) {
    return GdnDeferredCommitRegistry::instance().ensureLayerSlot(
        handle, ssm_cache, conv_cache, val_dtype, H, HV, K, V, conv_dim, conv_state_len, cap_B, cap_T);
}

void unregisterLayerOp(int64_t handle) {
    GdnDeferredCommitRegistry::instance().unregisterLayer(handle);
}

void clearDeviceOp(int64_t dev_idx) {
    GdnDeferredCommitRegistry::instance().clearDevice(dev_idx);
}

int64_t numActiveLayersOp(int64_t dev_idx) {
    return GdnDeferredCommitRegistry::instance().numActiveLayers(dev_idx);
}

int64_t commitActiveOp(const at::Tensor& accept_lengths,
                       const at::Tensor& seq_lengths_plus_1,
                       const at::Tensor& block_map,
                       int64_t           seq_size_per_block,
                       int64_t           min_valid_block_id,
                       bool              write_to_spec_slot) {
    return GdnDeferredCommitRegistry::instance().commitActive(
        accept_lengths, seq_lengths_plus_1, block_map, seq_size_per_block, min_valid_block_id, write_to_spec_slot, false);
}

int64_t commitActiveSrOp(const at::Tensor& accept_lengths,
                         const at::Tensor& seq_lengths_plus_1,
                         const at::Tensor& block_map,
                         int64_t           seq_size_per_block,
                         int64_t           min_valid_block_id,
                         bool              write_to_spec_slot,
                         bool              stochastic_round) {
    return GdnDeferredCommitRegistry::instance().commitActive(accept_lengths,
                                                              seq_lengths_plus_1,
                                                              block_map,
                                                              seq_size_per_block,
                                                              min_valid_block_id,
                                                              write_to_spec_slot,
                                                              stochastic_round);
}

std::unique_ptr<torch::Library> registerRtpGdnDeferredLibrary() {
    auto& dispatcher = c10::Dispatcher::singleton();
    if (dispatcher.findSchema({"rtp_gdn_deferred::commit_active", ""}).has_value()
        || dispatcher.findSchema({"rtp_gdn_deferred::ensure_layer_slot", ""}).has_value()) {
        return nullptr;
    }
    auto lib = std::make_unique<torch::Library>(
        torch::Library::DEF, "rtp_gdn_deferred", std::nullopt, __FILE__, __LINE__);
    lib->def(
        "ensure_layer_slot(int handle, Tensor ssm_cache, Tensor conv_cache, ScalarType val_dtype, "
        "int H, int HV, int K, int V, int conv_dim, int conv_state_len, int cap_B, int cap_T) "
        "-> (int, Tensor, Tensor, Tensor, Tensor, Tensor)",
        &ensureLayerSlotOp);
    lib->def("unregister_layer(int handle) -> ()", &unregisterLayerOp);
    lib->def("clear_device(int dev_idx) -> ()", &clearDeviceOp);
    lib->def("num_active_layers(int dev_idx) -> int", &numActiveLayersOp);
    lib->def(
        "commit_active(Tensor accept_lengths, Tensor seq_lengths_plus_1, Tensor block_map, "
        "int seq_size_per_block, int min_valid_block_id, bool write_to_spec_slot) -> int",
        &commitActiveOp);
    lib->def(
        "commit_active_sr(Tensor accept_lengths, Tensor seq_lengths_plus_1, Tensor block_map, "
        "int seq_size_per_block, int min_valid_block_id, bool write_to_spec_slot, "
        "bool stochastic_round=False) -> int",
        &commitActiveSrOp);
    return lib;
}

const std::unique_ptr<torch::Library> kRtpGdnDeferredLibrary = registerRtpGdnDeferredLibrary();

}  // namespace

}  // namespace rtp_llm
