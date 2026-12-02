#pragma once

#include "rtp_llm/cpp/cache/block_tree_cache/load/BlockTreeLoader.h"

namespace rtp_llm {
// The transport binds the physical copy batches before committing this request.
class HostMatchContext final: public LoadAsyncContext {
public:
    ~HostMatchContext() override;
    bool empty() const override { return false; }
    using Submit = std::function<bool()>;
    void bind(Submit submit);
    bool commit() override;
    bool abortPending() override;
    void resolved(size_t device_rows, bool reusable);
    std::shared_ptr<LoadAsyncContext> remoteCopy(BlockTreeCache& cache,
        const std::shared_ptr<HostPrefetchPreview>& preview, const std::shared_ptr<HostPrefetchMatch>& confirmed);
    std::optional<BlockTreeMatchResult> claim(BlockTreeCache& cache,
        const std::shared_ptr<HostPrefetchMatch>& warmed = {});
    std::optional<StagedHostAdmission> preview(BlockTreeCache& cache,
        const std::shared_ptr<HostPrefetchPreview>& remote);

private:
    friend class BlockTreeLoader;
    HostMatchContext(std::shared_ptr<LocalMatchAdmission> selection,
                     const std::shared_ptr<LoadContextCoordinator>& coordinator,
                     uint64_t id, StorageRequest request);
    std::shared_ptr<LocalMatchAdmission> selection();
    std::shared_ptr<LocalMatchAdmission> selection_;
    std::mutex submission_mutex_;
    Submit submit_;
    bool submitted_{false};
};

}  // namespace rtp_llm
