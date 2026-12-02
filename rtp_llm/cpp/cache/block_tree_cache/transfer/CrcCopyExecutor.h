#pragma once

#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "rtp_llm/cpp/cache/block_tree_cache/group_set/GroupSet.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/TransferTypes.h"
#include "rtp_llm/cpp/cache/block_tree_cache/transfer/CrcDumpWriter.h"
#include "rtp_llm/models_py/bindings/CrcBlockCopy.h"

namespace rtp_llm {

// One direction's CRC backend; no business callbacks run here. Async calls,
// including poll(), stopAdmission() and stopAndWaitForIo(), are serialized by the WorkLoop
// owner. Lifecycle callers may access it only after joining that owner. Legacy
// workers share a separate instance per direction and synchronize slot use.
// stopAndWaitForIo() closes admission and proves physical completion, leaving
// stage callbacks for poll(); it does not wait for business settlement.
std::vector<GroupSetPtr> crcTransferGroups(const std::vector<GroupSetPtr>& groups, bool enable_disk_cache);

class CrcCopyExecutor {
public:
    using DoneCallback = std::function<void(TransferResult)>;

    // Optional borrowed output: one zero-initialized record per batch, valid
    // through done. Only raw steady-clock boundaries; profiling stays upstream.
    struct Timing {
        int64_t slot_acquired_us{0}, submit_return_us{0}, completed_us{0};
    };

    // Groups have validated physical copy geometry. Slot count is per device.
    // TODO(legacy removal): remove the async parameter. Legacy passes false and
    // shares slots_per_device among the workers of one direction.
    CrcCopyExecutor(const std::vector<GroupSetPtr>& groups,
                    CrcCopyDirection                direction,
                    size_t                          max_batch,
                    size_t                          slots_per_device = 8,
                    int64_t                         world_rank       = 0,
                    std::shared_ptr<CrcDumpWriter>  dump_writer      = nullptr,
                    bool                            async            = true);
    ~CrcCopyExecutor();

    // TODO(legacy removal): remove copy() and its synchronous implementation.
    // Internal callers supply resolved descriptors and configured GroupSets,
    // PerRank has validated descriptor endpoints; the caller supplies one
    // direction/device per nonempty batch and one host view per descriptor.
    TransferResult copy(const std::vector<HostBufferView>&  hosts,
                        DescriptorView                      descriptors,
                        const std::vector<const GroupSet*>& groups);

    // false = Busy, without submission or callback; the caller retries later.
    // true = handled: this service has taken responsibility for exactly one result,
    // not necessarily a successful CUDA submission. Immediate errors call done
    // in this stack; accepted work calls it from poll(). A preparation exception precedes CUDA
    // submission and has no callback. Callbacks must not allocate, throw or reenter
    // this service. They only fill the owner's already allocated stage record.
    // The caller keeps descriptor storage, host buffers and business block
    // references valid through done, including deferred diagnostics.
    // WorkLoop supplies a validated, homogeneous CRC batch and a nonempty callback.
    bool trySubmit(const std::vector<HostBufferView>& hosts,
                   DescriptorView                     descriptors,
                   const GroupSetPtr&                 group,
                   DoneCallback                       done,
                   Timing*                            timing = nullptr);
    // Scans every device. Safe slots retire before their callbacks run.
    // true means undelivered work remains. Async slot access needs no mutex.
    // Result-mapping exceptions propagate from poll() and stopAndWaitForIo().
    bool poll();
    void stopAdmission();
    void stopAndWaitForIo();

private:
    struct Operation {
        explicit Operation(DescriptorView descriptors): descriptors(descriptors) {}
        std::optional<TransferResult>   result;
        GroupSetPtr                     group;
        DescriptorView                  descriptors;
        DoneCallback                    done;
        Timing*                         timing{nullptr};
    };
    struct Slot {
        std::unique_ptr<CrcCopyWorkspace> copy;
        int                               device{0};
        // TODO(legacy removal): remove updating; only legacy workers use it.
        bool                     updating{false};
        std::optional<Operation> operation;
    };
    // Construct metadata from the caller's resolved descriptor and GroupSet owner.
    // Precompute regular 3D regions once for each physical GroupSet.
    struct DeviceHostCopyTemplate {
        size_t member_index;
        void*  device_base;
        size_t host_offset;
        size_t width_bytes;
        size_t layer_count;
        size_t device_pitch;
    };
    static std::vector<DeviceHostCopyTemplate> initializeCopy3DTemplates(const GroupSet& group);

    CrcCopyItem makeItem(const HostBufferView&     host,
                         const TransferDescriptor& descriptor,
                         const GroupSetPtr&        group,
                         bool                      borrow_descriptor = false);
    // TODO(legacy removal): remove this synchronous slot execution helper.
    TransferResult
    execute(int device, const std::vector<CrcCopyItem>& items, CrcCopyDirection direction, DescriptorView descriptors);
    static TransferResult mapResult(CrcCopyState                       state,
                                    CrcCopyDirection                   direction,
                                    DescriptorView                     descriptors,
                                    const std::vector<CrcCopyFailure>& failures);
    void                  advance(Slot& slot, bool deliver);
    static int            deviceFor(const GroupSet& group);
    static TransferStatus statusFor(CrcCopyState state);

    const CrcCopyDirection                 direction_;
    std::map<int, std::vector<Slot>>       slots_;
    std::map<const GroupSet*, GroupSetPtr> groups_;
    std::map<const GroupSet*, std::vector<DeviceHostCopyTemplate>> templates_;
    // TODO(legacy removal): remove mutex_/cv_; only legacy workers use them.
    std::mutex              mutex_;
    std::condition_variable cv_;
    // TODO(legacy removal): remove async_ and its mode checks; keep accepting_.
    bool async_{false}, accepting_{true};
};

}  // namespace rtp_llm
