#pragma once

#include "grpc++/grpc++.h"
#include "autil/LoopThread.h"
#include "autil/ThreadPool.h"
#include "rtp_llm/cpp/model_rpc/LocalRpcServer.h"
#include "rtp_llm/cpp/model_rpc/PDCancelRegistry.h"
#include "rtp_llm/cpp/model_rpc/PrefillRequestLogger.h"
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace rtp_llm {

class PrefillRpcServer: public LocalRpcServer {
public:
    PrefillRpcServer() {}
    ~PrefillRpcServer();

    grpc::Status init(const EngineInitParams&                                maga_init_params,
                      std::unique_ptr<rtp_llm::ProposeModelEngineInitParams> propose_params,
                      py::object                                             mm_process_engine) override;
    void startServices() override;

    void   beginShutdown();
    size_t onflightRequestNum() override;

    grpc::Status Cancel(grpc::ServerContext* context, const CancelRequestPB* request, CancelResponsePB* response);

    grpc::Status GenerateStreamCall(grpc::ServerContext*                   context,
                                    const GenerateInputPB*                 request,
                                    grpc::ServerWriter<GenerateOutputsPB>* writer);

    grpc::Status BatchGenerateCall(grpc::ServerContext*        context,
                                   const BatchGenerateInputPB* request,
                                   BatchGenerateOutputsPB*     response) override;

    grpc::Status
    EnqueueBatch(grpc::ServerContext* context, const EnqueueBatchRequestPB* request, EnqueueBatchResponsePB* response);

    ::grpc::Status StartLoad(::grpc::ServerContext*                context,
                             const P2PConnectorStartLoadRequestPB* request,
                             P2PConnectorStartLoadResponsePB*      response);

    ::grpc::Status
    GetPeerInfo(::grpc::ServerContext* context, const GetPeerInfoRequestPB* request, GetPeerInfoResponsePB* response);

public:
    grpc::Status StartWriteBack(grpc::ServerContext*                       context,
                                const P2PConnectorStartWriteBackRequestPB* request,
                                P2PConnectorStartWriteBackResponsePB*      response);

    grpc::Status CancelWriteBack(grpc::ServerContext*                        context,
                                 const P2PConnectorCancelWriteBackRequestPB* request,
                                 P2PConnectorStartWriteBackResponsePB*       response);

private:
    ErrorInfo                             prepareMedia(const GenerateInputPB&                                              request,
                                                       std::shared_ptr<GenerateInput>&                                     input,
                                                       grpc::ServerContext*                                                context,
                                                       const opentelemetry::nostd::shared_ptr<opentelemetry::trace::Span>& span,
                                                       const PDCancelRegistry::Handle&                                     handle,
                                                       bool inherit_rpc_deadline = true);
    std::shared_ptr<autil::ThreadPool>    media_pool_;
    std::unique_ptr<PrefillRequestLogger> request_logger_;
    std::shared_ptr<PDCancelRegistry>     cancel_registry_;
    // Per-onflight tracker for [HANG-DIAG] watchdog. Each GenerateStreamCall
    // registers an entry on entry and removes it on return; the background
    // hang_diag_thread_ periodically scans for entries that have been alive
    // beyond a threshold and reports them with which step they last reached.
    // This is how we will catch the 5/22 P1-B-style stuck requests (where
    // GenerateStreamCall thread enters but never returns and prints nothing).
    enum class GenerateStreamStep : int {
        kEntry = 0,           // RemoteRpcServiceImpl entry, just past pd_separation/unique_key checks
        kAfterTransQuery,     // QueryConverter::transQuery + mm_processor done
        kAfterEngineEnqueue,  // engine_->enqueue returned (stream created and pushed to scheduler)
        kAfterPollStream,     // pollStreamOutput returned (success or error)
    };

    struct OnflightTracker {
        int64_t          request_id{0};
        int64_t          start_us{0};
        std::atomic<int> step{static_cast<int>(GenerateStreamStep::kEntry)};
    };

    class OnflightScope {
    public:
        OnflightScope(PrefillRpcServer* owner, int64_t request_id);
        ~OnflightScope();
        void markStep(GenerateStreamStep s);

    private:
        PrefillRpcServer*                owner_;
        int64_t                          request_id_;
        std::shared_ptr<OnflightTracker> tracker_;
    };

    struct BatchEntry {
        // Reserved before preprocessing; cleared when the local context finishes.
        bool                             reserved{false};
        std::unique_ptr<GenerateContext> context;
        std::weak_ptr<GenerateStream>    stream;
        int64_t                          deadline_ms{0};
        int64_t                          request_deadline_ms{0};
        bool                             attach_pending{false};
        bool                             expired{false};
        bool                             attached{false};
        uint64_t                         generation{0};
        std::function<void()>            cancel_alarm;
    };
    struct BatchEventOwner {
        explicit BatchEventOwner(PrefillRpcServer* server): server(server) {}
        std::mutex        mutex;
        PrefillRpcServer* server;
    };
    static std::function<void()> scheduleBatchEvent(std::weak_ptr<BatchEventOwner>         owner,
                                                    int64_t                                delay_ms,
                                                    std::function<void(PrefillRpcServer&)> callback);
    void                         registerBatchAttach(const std::string&       key,
                                                     const GenerateStreamPtr& stream,
                                                     int64_t                  timeout_ms,
                                                     int64_t                  request_deadline_ms,
                                                     int64_t                  now_ms);
    bool                         attachBatch(const std::string& key, int64_t now_ms);
    void                         expireBatchAttachment(const std::string& key, uint64_t generation, int64_t now_ms);
    void                         finishBatchStream(const std::string& key, uint64_t generation);
    bool                         batch_stopping_{false};
    std::mutex                   batch_mutex_;
    std::unordered_map<std::string, BatchEntry> batch_entries_;
    uint64_t                                    batch_generation_{0};
    std::shared_ptr<BatchEventOwner>            batch_event_owner_{std::make_shared<BatchEventOwner>(this)};

    void hangDiagTick();
    std::unique_ptr<GenerateContext>
                       makeBatchRequestContext(const GenerateInputPB&                                              request,
                                               const opentelemetry::nostd::shared_ptr<opentelemetry::trace::Span>& batch_span);
    static const char* stepName(int step);

    mutable std::mutex                                            onflight_trackers_mutex_;
    std::unordered_map<int64_t, std::shared_ptr<OnflightTracker>> onflight_trackers_;
    autil::LoopThreadPtr                                          hang_diag_thread_;
    int64_t                                                       hang_diag_warn_threshold_ms_{60 * 1000};
};

}  // namespace rtp_llm
