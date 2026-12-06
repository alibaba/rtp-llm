#pragma once
#include "rtp_llm/cpp/engine_base/stream/GenerateStream.h"
#include <cstdint>
#include <deque>
#include <optional>

namespace rtp_llm {

class NormalGenerateStream: public GenerateStream {
public:
    NormalGenerateStream(const std::shared_ptr<GenerateInput>& query,
                         const ModelConfig&                    model_config,
                         const RuntimeConfig&                  runtime_config,
                         const ResourceContext&                resource_context,
                         kmonitor::MetricsReporterPtr          metrics_reporter,
                         size_t                                extra_reserve_token_num = 0,
                         bool                                  perf_test               = false):
        GenerateStream(query,
                       model_config,
                       runtime_config,
                       resource_context,
                       metrics_reporter,
                       extra_reserve_token_num,
                       perf_test),
        request_id_(query->request_id),
        has_engram_token_windows_(model_config.attn_config.enable_engram_token_windows
                                  || !model_config.attn_config.v41_kv_source_layer_ids.empty()) {}

    bool                             beginFrontendMetricsStep() override;
    void                             endFrontendMetricsStep() override;
    bool                             publishFrontendMetrics(const FrontendMetricUpdate& update) override;
    bool                             hasPendingFrontendMetrics() const override;
    bool                             hasEngramTokenWindows() const override {
        return has_engram_token_windows_;
    }
    bool                             hasOutput() override;
    ErrorResult<GenerateOutputs>     nextOutput(int64_t wait_timeout_ms = 0) override;
    void                             updateOutput(const StreamUpdateInfo& update_info) override;
    GenerationPrefillCudaGraphStatus generationPrefillCudaGraphStatus() const override;
    ErrorResult<GenerateOutputs>     nextOutputForRpc(int64_t wait_timeout_ms = 0) override;

private:
    bool                   canDeferTerminalOutput(const StreamUpdateInfo& update_info) const;
    AuxInfo                prepareAuxInfo(size_t output_len) const;
    GenerateOutputs        snapshotTerminalOutput(const StreamUpdateInfo& update_info);
    static GenerateOutputs materializeTerminalOutput(GenerateOutputs output);
    GenerateOutputs        prepareGenerateOutput(const StreamUpdateInfo& update_info);
    void                   enqueueGenerateOutput(GenerateOutputs&& generate_results);
    bool                   consumerReadyWithoutLock() const override;
    torch::Tensor   selectLogits(const torch::Tensor& logits) const;
    void                   fillFrontendTimingCounters(GenerateOutputs& generate_results);
    void                   fillFrontendMetricCounters(GenerateOutputs& generate_results);
    GenerateOutputs        prepareFrontendMetricOutput();
    void                   enqueueLatestFrontendMetricOutput(GenerateOutputs&& generate_results);
    GenerateOutputs        takeLatestFrontendMetricOutput(GenerateOutputs&& marker);

    static constexpr size_t kOutputCapacity = 1000;

    int64_t                          request_id_{0};
    bool                             has_engram_token_windows_{false};
    bool                             finished_{false};
    GenerationPrefillCudaGraphStatus generation_prefill_cuda_graph_status_{
        GenerationPrefillCudaGraphStatus::NOT_REQUESTED};
    bool                                     frontend_timing_dirty_          = false;
    size_t                                   frontend_metrics_pending_steps_ = 0;
    uint64_t                                 frontend_sp_tpot_sequence_      = 0;
    std::vector<std::pair<uint64_t, double>> frontend_sp_tpot_samples_;
    bool                                     frontend_metric_marker_pending_ = false;
    std::optional<GenerateOutputs>           latest_frontend_metric_output_;
    std::function<void()>                    pending_prefill_publication_;
    std::deque<GenerateOutputs>              generate_outputs_;
};

std::shared_ptr<NormalGenerateStream> makeFakeStream(int                    max_new_tokens,
                                                     size_t                 reserved_blocks,
                                                     const ModelConfig&     model_config,
                                                     const RuntimeConfig&   runtime_config,
                                                     const ResourceContext& resource_context);

}  // namespace rtp_llm
