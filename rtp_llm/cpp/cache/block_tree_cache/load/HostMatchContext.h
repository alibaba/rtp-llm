#pragma once

#include "rtp_llm/cpp/cache/block_tree_cache/load/BlockTreeLoader.h"

namespace rtp_llm {
// The transport binds the physical copy batches before committing this request.
class HostMatchContext final: public LoadAsyncContext {
public:
    ~HostMatchContext() override;
    bool empty() const override { return false; }
    bool needBackendMatch() const override;
    bool startBackendMatch() override;
    bool planReady() const override;
    using Submit = std::function<bool()>;
    void bind(Submit submit);
    bool commit() override;
    bool abortPending() override;
    void resolved(size_t device_rows, bool reusable);
    // nullopt means the read is outstanding; a null context is a failed read.
    std::optional<std::shared_ptr<LoadAsyncContext>> remoteCopy(BlockTreeCache& cache);
    std::optional<StagedHostAdmission> plan(BlockTreeCache& cache, bool local_only = false);

private:
    friend class BlockTreeLoader;
    using Lookup = std::function<std::shared_ptr<HostMatchRead>()>;
    HostMatchContext(std::shared_ptr<LocalMatchAdmission> selection,
                     const std::shared_ptr<LoadContextCoordinator>& coordinator,
                     uint64_t id, StorageRequest request, Lookup lookup, bool allow_preview);
    std::shared_ptr<LocalMatchAdmission> selection_;
    Lookup lookup_;
    bool starting_{false};
    std::shared_ptr<HostMatchRead> read_;
    std::shared_ptr<HostPrefetchPreview> preview_;
    const bool allow_preview_;
    mutable std::mutex submission_mutex_;
    Submit submit_;
    bool submitted_{false};
};

}  // namespace rtp_llm
