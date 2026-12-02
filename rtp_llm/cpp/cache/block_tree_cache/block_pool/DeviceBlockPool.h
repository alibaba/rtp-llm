#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <torch/torch.h>

#include "rtp_llm/cpp/cache/BlockInfo.h"
#include "rtp_llm/cpp/cache/KVCacheResource.h"
#include "rtp_llm/cpp/cache/MemoryLayoutConfig.h"
#include "rtp_llm/cpp/cache/MemoryLayoutStrategy.h"
#include "rtp_llm/cpp/cache/block_tree_cache/block_pool/IBlockPool.h"

namespace rtp_llm {

class CacheStore;
class MemoryUtil;

// Config for the device (GPU) block pool. Derives BlockPoolConfigBase for the IBlockPool
// lifecycle; physical_block_count is reconciled against memory_layouts[*].block_num by
// normalizeConfig() - see DeviceBlockPool.cc.
struct DeviceBlockPoolConfig: public BlockPoolConfigBase {
    size_t                          total_size_bytes{0};
    std::vector<MemoryLayoutConfig> memory_layouts;
    bool                            use_pinned_cpu_backing{false};
    bool                            use_device_malloc_backing{false};
};

class DeviceBlockPool;
using DeviceBlockPoolPtr = std::shared_ptr<DeviceBlockPool>;

enum class DeviceBlockRefType : uint8_t {
    REQUEST,
    REMOTE_CONNECTOR,
    PD_CONNECTOR,
    COUNT,
};

class DeviceBlockPool: public IBlockPool {
public:
    explicit DeviceBlockPool(std::shared_ptr<const DeviceBlockPoolConfig> config);
    ~DeviceBlockPool() override;

    // Allocates the backing buffer, builds the per-layout MemoryLayoutStrategy objects and
    // the global-layer -> (layout, local layer) mapping. Invariants enforced via RTP_LLM_CHECK.
    bool init();

    void incRef(BlockIdxType block, DeviceBlockRefType ref_type = DeviceBlockRefType::REQUEST);
    void incRef(const BlockIdList& blocks, DeviceBlockRefType ref_type = DeviceBlockRefType::REQUEST);
    void decRef(BlockIdxType block, DeviceBlockRefType ref_type = DeviceBlockRefType::REQUEST);
    void decRef(const BlockIdList& blocks, DeviceBlockRefType ref_type = DeviceBlockRefType::REQUEST);

    // Prepare capacity before an asynchronous owner takes existing REQUEST
    // references. The release accepts null slots and reports capacity change
    // to its caller, which is responsible for notifying allocation waiters.
    void prepareDeferredRequestRelease();
    bool releaseDeferredRequestReferences(const BlockIdList& blocks) noexcept;

    // Storage I/O. Snapshot the callback and reserve free-list capacity before
    // acquiring the connector reference. Keep the pool alive until the token is
    // reset/destroyed. Release performs no allocation and isolates notification
    // exceptions.
    RemotePublicationPin pinForRemotePublication(BlockIdxType block);
    // Atomically test allocation and pin; empty for invalid/unallocated pages.
    // Allocation/callback failures still propagate before acquiring a reference.
    RemotePublicationPin tryPinForRemotePublication(BlockIdxType block);

    // Pin a request-owned P/D destination while its stream protects the block table.
    // The new writer requires exclusive request ownership before acquiring its pin.
    RemotePublicationPin tryPinForPDLoad(BlockIdxType block);

    struct ReferencePinDeleter {
        BlockIdList           blocks;
        DeviceBlockRefType    type = DeviceBlockRefType::REQUEST;
        std::function<void()> notify;
        void operator()(DeviceBlockPool* pool) const noexcept;
    };
    using ReferencePin = std::unique_ptr<DeviceBlockPool, ReferencePinDeleter>;
    // The pin's owner keeps this pool alive. A batch is acquired all at once,
    // and destroying the pin releases exactly those references without allocating.
    ReferencePin pinReferences(BlockIdList blocks, DeviceBlockRefType type);
    void setPdCapacityChangeCallback(std::weak_ptr<const std::function<void()>> callback);

    struct RequestReferenceUpdate {
        BlockIdxType block;
        int          old_count;
        int          new_count;
    };
    // Atomically replace caller-owned references and allocate replacements.
    // Each entry describes old_count > 0 references to a block and their new
    // multiplicity (>= 0). Duplicate blocks are coalesced; unchanged references
    // may be omitted. Reclaimable blocks are selected in first-occurrence order.
    // The caller must serialize access/sharing of its resource through publication.
    // On capacity failure ownership is unchanged, replacements is empty, and
    // required_free_blocks reports the total free capacity needed after transfers.
    bool tryReplaceRequestReferences(const std::vector<RequestReferenceUpdate>& reference_updates,
                                     int                                        replacement_count,
                                     BlockIndicesType&                          replacements,
                                     int&                                       required_free_blocks);
    bool isExclusiveRequestBlock(BlockIdxType block) const;
    bool hasRequestRef(BlockIdxType block) const;

    uint32_t refCount(BlockIdxType block) const;
    using IBlockPool::referencedBlocksNum;
    size_t referencedBlocksNum(DeviceBlockRefType ref_type = DeviceBlockRefType::REQUEST) const;

    struct ReferenceStats {
        TreeReferenceStats tree;
        size_t             request_ref_blocks;
        size_t             remote_connector_ref_blocks;
        size_t             pd_connector_ref_blocks;
    };
    // Snapshot existing per-pool counters together under the pool mutex.
    ReferenceStats referenceStats() const;

    // Stable CUDA device index of the backing buffer. Returns -1 for non-CUDA builds.
    int deviceIndex() const;

    MemoryType                 where() const;
    std::vector<torch::Tensor> allLayerCacheBase() const;
    std::vector<torch::Tensor> allLayerScaleCacheBase() const;

    void    regUserMr(size_t model_id, std::shared_ptr<CacheStore> cache_store = nullptr);
    void    deregUserMr();
    int64_t getMrCostTimeMs() const {
        return mr_cost_time_ms_;
    }
    BlockAddrInfo          convertIndexToAddr(int layer_id, BlockIdxType block) const;
    std::vector<BlockInfo> convertIndexToBuffer(int layer_id, BlockIdxType block) const;
    std::vector<BlockInfo>
    convertIndexToBuffer(int layer_id, BlockIdxType block, int partition_count, int partition_id) const;

    const DeviceBlockPoolConfig& config() const;

    void* getBaseAddress() const {
        return cache_base_ptr_;
    }
    bool usesDedicatedDeviceAllocation() const {
        return uses_dedicated_device_allocation_;
    }
    size_t getAllocationSizeBytes() const {
        return allocation_size_bytes_;
    }
    size_t getTotalSizeBytes() const;
    size_t blockSizeBytes() const override;

    std::string debugString() const override;

protected:
    void onFirstTreeRefNoLock(BlockIdxType block) override;
    bool onLastTreeRefNoLock(BlockIdxType block) override;
    bool hasExternalRefNoLock(BlockIdxType block) const override;

private:
    template<DeviceBlockRefType RefType>
    RemotePublicationPin pinForIONoLock(BlockIdxType block);
    void releaseIOPin(BlockIdxType block, DeviceBlockRefType type, const std::function<void()>& notify) noexcept;
    void decRefNoLock(BlockIdxType block, size_t type_index);
    std::weak_ptr<const std::function<void()>> pd_capacity_changed_;
    void incrementRefNoLock(BlockIdxType block, size_t type);
    bool                         hasRequestRefNoLock(BlockIdxType block) const;
    bool                         isExclusiveRequestBlockNoLock(BlockIdxType block) const;
    // global_layer_id -> {layout_index, local_layer_id}
    std::pair<int, int> mapGlobalLayerIdToLocal(int global_layer_id) const;
    void                checkLayoutValidity(int layout_id) const;

    // Helper functions for init()
    static std::shared_ptr<const DeviceBlockPoolConfig>
         normalizeConfig(const std::shared_ptr<const DeviceBlockPoolConfig>& config);
    void initializeCacheBuffer();
    void initializePinnedCpuBuffer();
    void initializeDeviceMallocBuffer();
    void initializeLayerMappings();
    void initializeLayoutStrategies();

    // Helper functions for initializeLayoutStrategies()
    void          processMemoryLayout(size_t layout_idx, const torch::Tensor& full_tensor, size_t& global_layer_begin);
    torch::Tensor createTensor(const torch::Tensor& full_tensor,
                               int64_t              offset,
                               int64_t              size,
                               size_t               layout_idx,
                               const std::string&   tensor_type);
    void          initializeLayoutStrategy(size_t                    layout_idx,
                                           const MemoryLayoutConfig& layout_cfg,
                                           torch::Tensor&            kv_cache_tensor,
                                           torch::Tensor&            kv_scale_tensor);
    void processLayerTensors(size_t layout_idx, const MemoryLayoutConfig& layout_cfg, size_t& global_layer_begin);

    // Helper functions for regUserMr/deregUserMr
    void retireRegisteredBuffers();
    void registerUserMrForBuffer(std::shared_ptr<MemoryUtil> memory_util,
                                 size_t                      layout_idx,
                                 size_t                      offset_bytes,
                                 size_t                      bytes,
                                 size_t                      stride_bytes,
                                 bool                        gpu,
                                 const std::string&          buffer_type);

private:
    static constexpr size_t                          kRefTypeCount = static_cast<size_t>(DeviceBlockRefType::COUNT);
    std::vector<uint32_t> refcounts_;
    std::array<std::vector<uint32_t>, kRefTypeCount> refcounts_by_type_;
    std::array<size_t, kRefTypeCount>                referenced_block_counts_{};

    torch::Tensor cache_aligned_buffer_;
    void*         cache_base_ptr_{nullptr};
    size_t        allocation_size_bytes_{0};
    bool          uses_dedicated_device_allocation_{false};

    std::mutex                  registration_mutex_;
    std::vector<void*>          registered_buffers_;
    int64_t                     mr_cost_time_ms_ = 0;
    std::shared_ptr<CacheStore> cache_store_;

    std::vector<std::unique_ptr<MemoryLayoutStrategy>> layout_strategies_;
    std::vector<std::pair<int, int>>                   global_layer_to_local_;
    std::vector<torch::Tensor>                         global_layer_kv_tensors_;
    std::vector<torch::Tensor>                         global_layer_kv_scale_tensors_;
};

}  // namespace rtp_llm
