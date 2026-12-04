#pragma once

#include <atomic>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <optional>
#include <vector>
#include "kmonitor/client/MetricsReporter.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/engine_base/Executor.h"
#include "rtp_llm/cpp/normal_engine/NormalBatchStreamProcessor.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/models_py/bindings/core/DeviceData.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/models/eplb/ExpertBalancer.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/normal_engine/AsyncRunner.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsVerifyRunner.h"
#include "rtp_llm/cpp/normal_engine/speculative/SpeculativeSampler.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpDSparkSampling.h"
#include "rtp_llm/cpp/normal_engine/speculative/DSparkAdaptiveBudget.h"

namespace rtp_llm {

struct MtpMetricsCollector {
    std::shared_ptr<PendingFrontendSpTpotSample> frontend_tpot_sample;
    RtpLLMExecutorMetricsCollector               executor_collector;
    RtpLLMTokenPSMetricsCollector                tps_collector;
    RtpLLMSpeculativeEngineMetricsCollector      sp_engine_collector;
    int64_t                                      generate_execute_time_us = 0;

    // Accepted decode tokens bucketed by stream priority; the bucket sums add
    // up exactly to sp_engine_collector.total_accepted_token_num.
    std::map<int32_t, int64_t> accepted_token_num_by_priority;

    bool not_skip = false;
};

class MtpExecutor: public Executor {
public:
    using CacheStatusSnapshotRefreshCallback = std::function<void(const std::list<GenerateStreamPtr>&)>;

    explicit MtpExecutor(const EngineInitParams&                        params,
                         std::unique_ptr<ProposeModelEngineInitParams>& propose_params,
                         const std::shared_ptr<KVCacheManager>&         cache_manager,
                         MlaOpsType                                     mla_ops_type            = MlaOpsType::AUTO,
                         int32_t                                        kv_cache_group_num      = 1,
                         const std::vector<int32_t>&                    kv_cache_layer_to_group = {},
                         bool                                           warm_up                 = false,
                         CacheStatusSnapshotRefreshCallback             cache_status_snapshot_refresh_callback = {},
                         std::function<void()>                          profile_step_start = {},
                         std::function<void()>                          profile_step_finish = {});

    absl::Status process(const std::list<GenerateStreamPtr>& streams, int64_t schedule_time_us = 0) override;
    bool         updateEplbConfig(const EPLBConfig& config) override;
    void         notifyStop() override;

    void setTargetModel(std::unique_ptr<ModelBase> model) {
        model_ = std::move(model);
    }

    void setDraftModel(std::unique_ptr<ModelBase> model) {
        draft_model_ = std::move(model);
    }

    void setBatchProcessor(std::unique_ptr<MtpBatchStreamProcessor> processor) {
        batch_stream_processor_ = std::move(processor);
    }

    void setFastTopKSampler(std::unique_ptr<speculative::FastTopKSampler> sampler) {
        fast_topk_sampler_ = std::move(sampler);
    }

    void setSpeculativeSampler(std::unique_ptr<speculative::SpeculativeSampler> sampler) {
        speculative_sampler_ = std::move(sampler);
    }

    void setSampler(std::unique_ptr<Sampler> sampler) {
        sampler_ = std::move(sampler);
    }

public:
    static GenerateStreamPtr createMinFakePrefillStream(int                    max_new_tokens,
                                                        const ModelConfig&     model_config,
                                                        const RuntimeConfig&   runtime_config,
                                                        const ResourceContext& resource_context);
    static GenerateStreamPtr createMinFakeDecodeStream(int                    max_new_tokens,
                                                       const ModelConfig&     model_config,
                                                       const RuntimeConfig&   runtime_config,
                                                       const ResourceContext& resource_context,
                                                       int                    vocab_size);

protected:
    struct MtpForwardClaims;

    struct AcceptLenMetricsSnapshot {
        int64_t total_accept_len        = 0;
        int64_t total_stream_num        = 0;
        int64_t total_propose_token_num = 0;
        int64_t total_verify_draft_token_num = -1;
        // Per-priority accept counts derived from the same staged accept_len
        // rows as total_accept_len, so the bucket sums match it exactly.
        std::map<int32_t, int64_t> accept_len_by_priority;
        bool                       valid = false;
    };

    bool isTpRank0() const;
    struct DSparkVerifyPlan {
        // -1 means the original full-width path (full budget, or no plan).
        int64_t                           draft_budget = -1;
        std::optional<DSparkCapacityPlan> capacity;
        std::vector<int64_t>              stable_order;
        // Adaptive observations preserve proposal row identities even if the
        // scheduler reorders or retires streams before the D2H copy completes.
        std::vector<int64_t>          request_ids;
        double                        budget_per_request = -1;
        std::shared_ptr<torch::Event> start_event;
    };
    void             resolveFixedDSparkBudget(DSparkVerifyPlan& plan, int64_t batch) const;
    DSparkVerifyPlan runDSparkProposal(GptModelInputs&         proposal_input,
                                       const StreamGroups&     stream_groups,
                                       const DSparkRoundState& round_state,
                                       SamplerOutput&          draft_sampler_output,
                                       int64_t&                model_forward_us);
    DSparkVerifyPlan prepareDSparkVerifyPlan(const StreamGroups& groups);
    void             consumeDSparkBudgetObservations();
    void             stageDSparkBudgetObservation(const DSparkVerifyPlan&       plan,
                                                  const torch::Tensor&          confidence,
                                                  std::shared_ptr<torch::Event> finish);
    GptModelOutputs  runDSparkProposeForward(GptModelInputs& input);
    SamplerOutput    sampleDSparkDraft(const StreamGroups&  groups,
                                       const torch::Tensor& logits,
                                       const torch::Tensor& anchors,
                                       const torch::Tensor& confidence_hidden_logits);
    absl::Status     decodeDSparkStep(const std::list<GenerateStreamPtr>& streams, MtpMetricsCollector& metrics);
    absl::Status     dispatchDSparkDecode(const StreamGroups&                          groups,
                                          const speculative::SpeculativeSamplerOutput& output,
                                          MtpTargetLogprobs                            logprobs,
                                          const DSparkRoundState&                      round,
                                          std::shared_ptr<torch::Event>                commit_done,
                                          std::shared_ptr<MtpForwardClaims>            claims);
    bool finishDSparkPrefillCachePublication(const GptModelInputs& input, const std::list<GenerateStreamPtr>& streams);

    void                 adaptivePredict(const StreamGroups& groups, int step, const torch::Tensor& logits);
    std::vector<int64_t> adaptiveRequestIds(const StreamGroups& groups);

    void maybePrintModelInput(const GptModelInputs& model_input, const std::string& prefix) const;

    absl::Status prefillStep(const std::list<GenerateStreamPtr>& streams,
                             MtpMetricsCollector&                metrics_collector,
                             int64_t                             schedule_time_us);

    absl::Status decodeStep(const std::list<GenerateStreamPtr>& streams, MtpMetricsCollector& metrics_collector);

    // decodeStep helpers — extracted to keep decodeStep readable. Each helper
    // owns a single phase (sync, prepare, forward, broadcast, dispatch) and
    // preserves the original PROFILE_SCOPE labels.
    // REBASE CONFLICT CONTEXT(518707c73): keep new base async target/draft
    // prepare runners and add source branch previous-bookkeeping stream ordering.
    void            waitPreviousBookkeepingAndKvSwaps(const std::list<GenerateStreamPtr>& streams);
    void            prepareGrpcMtpDeviceState(const std::list<GenerateStreamPtr>& streams, TensorHolder& host_holder);
    void            launchTargetVerifyPrepareAsync(const GptModelInputs& model_input, size_t batch_size);
    void            launchDraftPrefillPrepareAsync(const GptModelInputs& model_input);
    GptModelOutputs runTargetVerifyForward(GptModelInputs& model_input, const StreamGroups& stream_groups);
    void            debugCheckLinearBlockMapAtKernelRead(const GptModelInputs& model_input,
                                                         const StreamGroups&   stream_groups) const;
    void            broadcastPostRejectionInputs(GptModelInputs&      model_input,
                                                 const StreamGroups&  stream_groups,
                                                 const torch::Tensor& selected_tokens = {});
    GptModelOutputs runDraftPrefillForward(GptModelInputs& model_input);
    SpecLogitsVerifyRunner::LaunchResult
         buildSpecLogitsVerifyInline(const std::list<GenerateStreamPtr>& streams,
                                     const torch::Tensor&                draft_tokens,
                                     std::shared_ptr<torch::Event>       draft_tokens_ready_event,
                                     bool                              skip_finished_streams = false);
    void collectDecodeMetrics(const StreamGroups&                          stream_groups,
                              torch::Event&                                accept_len_ready_event,
                              const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                              MtpMetricsCollector&                         metrics_collector);
    std::shared_ptr<MtpTargetLogprobs>
                 launchEarlyMtpTargetLogprobsFinalize(const StreamGroups&                          stream_groups,
                                                      const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                                      MtpTargetLogprobs                            target_logprobs,
                                                      std::shared_ptr<torch::Event>                rejection_event);
    void         finishEarlyMtpTargetLogprobsFinalize(std::shared_ptr<MtpTargetLogprobs>& early_finalize_state,
                                                      MtpTargetLogprobs&                  target_logprobs);
    absl::Status dispatchDecodeOutput(const StreamGroups&                          stream_groups,
                                      const std::list<GenerateStreamPtr>&          streams,
                                      const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                      MtpTargetLogprobs                            target_logprobs,
                                      GptModelOutputs                              draft_prefill_model_output,
                                      SamplerOutput                                draft_prefill_sampler_output,
                                      std::shared_ptr<torch::Event>                rejection_event,
                                      std::shared_ptr<torch::Event>                draft_event,
                                      std::shared_ptr<MtpForwardClaims>            forward_claims = nullptr);

    void draftModelDecode(GptModelInputs&             model_input,
                          const StreamGroups&         stream_groups,
                          std::vector<torch::Tensor>& draft_probs_list,
                          torch::Tensor&              draft_token_ids_t,
                          int64_t&                    model_forward_us);

    bool useDeviceInput() const;
    bool checkDeviceInput() const;
    void ensureModelInputsOnCuda(GptModelInputs& model_input, const char* tag);
    void checkModelInputsOnCuda(const GptModelInputs& model_input, const char* tag) const;

    AcceptLenMetricsSnapshot consumePendingAcceptLenMetrics();
    void                     stageAcceptLenMetrics(const torch::Tensor& accept_len,
                                                   torch::Event&        accept_len_ready_event,
                                                   size_t               stream_count,
                                                   std::vector<int32_t> row_priorities,
                                                   const torch::Tensor& prepared_rows = {},
                                                   const torch::Tensor& prepared_total = {});

    void prepareStreams(const std::list<GenerateStreamPtr>& streams,
                        std::list<GenerateStreamPtr>&       prefill_streams,
                        std::list<GenerateStreamPtr>&       decode_streams);

    // Spec-decode hand-off: when the source model exposes a pre-output-projection
    // residual buffer (DSv4 pre-hc [T, hc*D]), swap it into the C++ hidden-state
    // carrier. The source returns the full buffer; consumers slice as needed.
    void maybeOverrideLastHiddenWithMtpBuffer(GptModelInputs& model_input,
                                              ModelBase&      source,
                                              bool            request_actual_rows = false);
    void maybeOverrideLastHiddenWithMtpBuffer(GptModelOutputs& model_output, ModelBase& source);

    // Env-gated stream-async switch. Default off unless
    // RTP_LLM_STREAM_ASYNC=1 is exported at server start.
    bool useStreamAsync() const;

    // REBASE CONFLICT CONTEXT(cdc1b18b6): source branch added async device-state
    // gating for GLM5 MTP; keep it with the new base stop_requested_ path.
    bool useAsyncDeviceState() const;

    bool useAsyncPrepare() const;

    // Opt-in gate to skip the broad sync at decodeStep start.
    // Device state, epoch-guarded clears, and single-slotted workers preserve
    // correctness while bookkeeping overlaps the next step.
    bool useDropBroadSync() const;
    bool useForwardOverlap() const;
    static bool supportsForwardOverlapHiddenState(const ModelConfig& target, const ModelConfig& draft);

    bool shouldSkipFakeStreamForStop(const GptModelInputs& model_input, const char* phase) const;

    // Attach next-step device state, then fork a worker that waits on caller-
    // recorded rejection/draft events and runs D2H/specUpdate/KV release off
    // the main thread.
    absl::Status dispatchDecodeAsync(const StreamGroups&                          stream_groups,
                                     const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                     MtpTargetLogprobs                            target_logprobs,
                                     MergedOutput                                 draft_prefill_output,
                                     std::shared_ptr<torch::Event>                rejection_event,
                                     std::shared_ptr<torch::Event>                draft_event,
                                     std::shared_ptr<MtpForwardClaims>            forward_claims = nullptr);

    // Synchronous dispatch also publishes the same per-stream device state as
    // the async path, using the host seqLength after specUpdate as truth.
    void publishSyncMtpDeviceState(const StreamGroups&                          stream_groups,
                                   const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                   const MergedOutput&                          draft_prefill_output);

    void releaseAllModelBuffers();

private:
    std::unique_ptr<ModelBase>                                               model_;
    std::unique_ptr<Sampler>                                                 sampler_;
    std::unique_ptr<MtpBatchStreamProcessor>                                 batch_stream_processor_;
    std::shared_ptr<KVCacheManager>                                          cache_manager_;
    bool                                                                     enable_ffn_disaggregate_ = false;
    bool                                                                     enable_detail_log_       = false;
    int                                                                      tp_rank_                 = 0;
    ParallelismConfig                                                        parallelism_config_;
    kmonitor::MetricsReporterPtr                                             metrics_reporter_ = nullptr;
    MetricsLoopReporter<RtpLLMTokenPSMetrics, RtpLLMTokenPSMetricsCollector> tps_reporter_;
    // REBASE CONFLICT CONTEXT(b08feda05): source branch did not have the new
    // wall-clock TPS reporter. Keep it because constructor initialization and
    // process metrics in the new base depend on it.
    WallClockMetricsLoopReporter<RtpLLMWallClockTokenPSMetrics, RtpLLMTokenPSMetricsCollector> wall_tps_reporter_;
    std::shared_ptr<ExpertBalancer>                                                            expert_balancer_;
    size_t                                                                                     vocab_size_;

    // for mtp
    DataType                                         data_type_;
    size_t                                           hidden_size_;
    size_t                                           propose_step_;
    size_t                                           draft_vocab_size_;
    bool                                             adaptive_verification_ = false;
    bool                                             glm5_target_ = false;
    std::shared_ptr<py::object>                      adaptive_session_;
    std::map<std::weak_ptr<GenerateStream>, int64_t, std::owner_less<std::weak_ptr<GenerateStream>>>
                                                     adaptive_request_ids_;
    int64_t                                          adaptive_next_request_id_  = 0;
    bool                                             mtp_indexer_share_enabled_ = false;
    bool                                             forward_overlap_supported_ = false;
    int64_t                                          mtp_indexer_topk_          = 0;
    std::shared_ptr<ModelBase>                       draft_model_;
    std::shared_ptr<ModelBase>                       seed_decode_draft_model_;
    std::shared_ptr<ModelBase>                       sp_prefill_draft_model_;
    std::unique_ptr<speculative::SpeculativeSampler> speculative_sampler_;
    std::unique_ptr<speculative::FastTopKSampler>    fast_topk_sampler_;

    // Keeps async copy source tensors alive across release points.
    TensorHolder buffer_holder_;

    bool                               warm_up_;
    RoleType                           role_type_;
    CacheStatusSnapshotRefreshCallback cache_status_snapshot_refresh_callback_;
    std::function<void()>              profile_step_start_;
    std::function<void()>              profile_step_finish_;

    // True when any KV-cache group is CacheGroupType::LINEAR (RWKV / Mamba /
    // hybrid linear+full). Per-step state advances every token, so the page
    // table must be re-gathered between draft propose and target verify.
    bool is_linear_attention_model_ = false;

    // group id tensors
    torch::Tensor target_kv_cache_layer_to_group;
    torch::Tensor draft_kv_cache_layer_to_group;

    torch::Tensor d2t_map_;

    bool is_dspark_ = false;
    // Dedicated PREFILL workers only seed DSpARK's draft feature KV and must
    // not construct proposal wrappers or require proposal-only Markov weights.
    bool          dspark_prefill_commit_only_ = false;
    torch::Tensor dspark_markov_w1_;
    torch::Tensor dspark_markov_w2_;
    // Confidence and packed/adaptive verification support V4.1 and GLM 5.3;
    // proposal width stays fixed.
    std::string   dspark_confidence_mode_ = "off";
    torch::Tensor dspark_confidence_head_;
    bool          dspark_confidence_bf16_output_ = false;
    // Independent sigmoid temperature; checkpoint training temperature is unknown.
    double                                             dspark_confidence_temperature_ = 1.0;
    double                                             dspark_verify_budget_          = -1;
    std::vector<int64_t>                               dspark_draft_rows_by_batch_;
    bool                                               dspark_packed_verify_ = false;
    std::unique_ptr<speculative::DSparkAdaptiveBudget> dspark_adaptive_budget_;
    struct DSparkBudgetObservation {
        std::vector<int64_t>          request_ids;
        int                           budget_per_request;
        torch::Tensor                 confidence_cpu;
        std::shared_ptr<torch::Event> start_event;
        std::shared_ptr<torch::Event> finish_event;
        std::shared_ptr<torch::Event> ready_event;
    };
    std::deque<DSparkBudgetObservation>         dspark_budget_observations_;
    int64_t                                     dspark_last_budget_batch_ = -1;
    int                                         dspark_last_budget_       = -1;
    std::unique_ptr<speculative::DSparkSampler> dspark_sampler_;
    torch::Stream                               dspark_cache_store_sync_stream_;
    torch::Tensor                               dspark_cache_store_status_;

    torch::Stream collect_metrics_stream_;
    torch::Tensor metrics_accept_len_sum_gpu_;
    torch::Tensor metrics_accept_len_sum_cpu_;
    // Per-stream accept_len rows staged next to the scalar sum so priority
    // buckets can be rebuilt on consume without an extra sync.
    torch::Tensor                 metrics_accept_len_rows_gpu_;
    torch::Tensor                 metrics_accept_len_rows_cpu_;
    std::vector<int32_t>          metrics_accept_len_row_priorities_;
    std::shared_ptr<torch::Event> metrics_accept_len_ready_event_;
    int64_t                       metrics_accept_len_stream_num_        = 0;
    int64_t                       metrics_accept_len_propose_token_num_ = 0;
    int64_t                       metrics_accept_len_verify_token_num_  = -1;

    AsyncRunner                             target_verify_prepare_runner_;
    AsyncRunner                             draft_prefill_prepare_runner_;
    AsyncRunner                             spec_logits_verify_async_runner_;
    std::unique_ptr<SpecLogitsVerifyRunner> spec_logits_verify_runner_;

    // Bookkeeping worker for stream-async decode dispatch. It owns a CUDA
    // stream + thread and runs D2H/specUpdate/KV release off the main thread.
    AsyncRunner spec_bookkeeping_runner_;

    std::atomic<bool> stop_requested_{false};
};
};  // namespace rtp_llm
