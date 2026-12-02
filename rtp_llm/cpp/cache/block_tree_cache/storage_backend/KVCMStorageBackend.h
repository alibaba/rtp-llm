#pragma once

#include "StorageBackend.h"

namespace rtp_llm {

// StorageBackend supplies admission, deadlines and page pins. Both native
// bindings delegate publication to this coordinator. The transport may
// deliver immediately or from an RPC completion thread.
class KVCMStorageBackend: public StorageBackend {
public:
    using StorageBackend::StorageBackend;
    bool supportsPositionalReplicas() const noexcept final {
        return true;
    }

protected:
    struct ReadSettlement {
        Task collect;    // check the evidence for the selected locations
        Task delivered;  // publish any engine-local completion observation
        Task fail;       // preserve recovery ownership on unknown completion
        Task finished;
    };
    using ReadReady = std::function<void(ReadSettlement)>;
    struct WriteSettlement {
        Task collect;   // obtain and validate all required payload evidence
        Task publish;   // close the SDK lease and prove visibility
        Task abort;     // conditional cleanup of an unclosed lease
        std::function<void(bool)> fail;  // transfer uncertain custody to the engine, then rethrow
        Task finished;  // optional metrics after either terminal outcome
    };
    using WriteReady = std::function<void(WriteSettlement)>;

    virtual StorageMatchResult lookup(const StorageRequest& request)                                           = 0;
    virtual bool submitRead(const StorageRequest&, const std::shared_ptr<StorageBackendMatchMeta>&, ReadReady) = 0;
    virtual bool submitWrite(const StorageRequest& request, WriteReady ready, WritePinFilter retain_pins)      = 0;

private:
    StorageMatchResult matchImpl(const StorageRequest&) final;
    bool readAsyncImpl(const StorageRequest&, const std::shared_ptr<StorageBackendMatchMeta>&, ReadCompletion) final;
    bool usesAsyncPayload(const StorageRequest&, bool) const noexcept final {
        return true;
    }
    bool startWriteImpl(const StorageRequest&, WriteCompletion, WritePinFilter) final;
    // The public backend always provides continuations for owned payloads.
    void readImpl(const StorageRequest&, const std::shared_ptr<StorageBackendMatchMeta>&) final;
    void writeImpl(const StorageRequest&) final;
};

}  // namespace rtp_llm
