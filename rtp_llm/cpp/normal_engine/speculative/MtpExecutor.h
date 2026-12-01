#pragma once

#include <functional>
#include <future>
#include <initializer_list>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <vector>
#include "kmonitor/client/MetricsReporter.h"
#include "rtp_llm/cpp/cache/KVCacheManager.h"
#include "rtp_llm/cpp/engine_base/Executor.h"
#include "rtp_llm/cpp/normal_engine/NormalBatchStreamProcessor.h"
#include "rtp_llm/models_py/bindings/core/Types.h"
#include "rtp_llm/models_py/bindings/core/DeviceData.h"
#include "rtp_llm/cpp/metrics/RtpLLMMetrics.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/normal_engine/AsyncRunner.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsVerifyRunner.h"
#include "rtp_llm/cpp/normal_engine/speculative/SpeculativeSampler.h"
#include "rtp_llm/cpp/normal_engine/speculative/DSparkAdaptiveBudget.h"

namespace rtp_llm {

enum class ModelInputsModelRole;

class ModelInputsLogger;

struct MtpMetricsCollector {
    RtpLLMExecutorMetricsCollector          executor_collector;
    RtpLLMTokenPSMetricsCollector           tps_collector;
    RtpLLMSpeculativeEngineMetricsCollector sp_engine_collector;

    // Accepted decode tokens bucketed by stream priority; the bucket sums add
    // up exactly to sp_engine_collector.total_accepted_token_num.
    std::map<int32_t, int64_t> accepted_token_num_by_priority;

    bool not_skip = false;
};

class MtpExecutor: public Executor {
public:
    explicit MtpExecutor(const EngineInitParams&                        params,
                         std::unique_ptr<ProposeModelEngineInitParams>& propose_params,
                         const std::shared_ptr<KVCacheManager>&         cache_manager,
                         MlaOpsType                                     mla_ops_type       = MlaOpsType::AUTO,
                         int32_t                                        kv_cache_group_num = 1);

    absl::Status process(const std::list<GenerateStreamPtr>& streams, int64_t schedule_time_us = 0) override;
    void flushDeferredPpuOutput();
    void configurePpuBookkeepingWorker(std::function<void()> setup);

    void setTargetModel(std::unique_ptr<ModelBase> model) {
        model_ = std::move(model);
    }

    void setDraftModel(std::unique_ptr<ModelBase> model) {
        draft_model_ = std::move(model);
    }

    void setBatchProcessor(std::unique_ptr<MtpBatchStreamProcessor> processor) {
        batch_stream_processor_ = std::move(processor);
    }

    void setDraftPrefillModel(std::unique_ptr<ModelBase> model) {
        sp_prefill_draft_model_ = std::move(model);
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

    void setStopControl(std::function<bool()> requested, std::function<void()> observed) {
        stop_requested_ = std::move(requested);
        stop_observed_  = std::move(observed);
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
                                                       int                    vocab_size,
                                                       bool                   is_dspark = false);
    static bool              mustWaitBeforeStreamPreparation(bool stream_async,
                                                             bool drop_broad_sync,
                                                             bool linear_attention,
                                                             bool cache_snapshot_ready = false);
    static int               selectMtpPreviousSeqLenUpperBound(bool pending, int previous_next_bound, int host_seq_len);

protected:
    static bool                          v41AsyncCacheReservationAllowed(const std::string& model_type,
                                                                         RoleType           role_type,
                                                                         int                tp_size,
                                                                         bool               linear_attention);
    static std::shared_ptr<torch::Event> bookkeepingReadyEvent(bool v41_async_reservation,
                                                               const std::shared_ptr<torch::Event>& transfer_event,
                                                               const std::shared_ptr<torch::Event>& draft_event);
    static bool dsparkPrefillCPRoleIsValid(const PrefillCPConfig& prefill_cp_config, RoleType role_type);
    static bool dsparkDraftGraphAllowed(bool is_dspark, RoleType role_type);
    struct AcceptLenMetricsSnapshot {
        int64_t total_accept_len             = 0;
        int64_t total_stream_num             = 0;
        int64_t total_propose_token_num      = 0;
        int64_t total_verify_draft_token_num = 0;
        // Per-priority accept counts derived from the same staged accept_len
        // rows as total_accept_len, so the bucket sums match it exactly.
        std::map<int32_t, int64_t> accept_len_by_priority;
        bool                       valid = false;
    };

    bool isTpRank0() const;
    bool reduceDSparkCacheStoreStatus(bool local_ok);
    bool finishDSparkPrefillCachePublication(bool                                pd_separation,
                                             const std::list<GenerateStreamPtr>& streams,
                                             const std::function<void()>&        target_finish = {},
                                             const std::function<void()>&        draft_finish  = {});

    void maybeOverrideLastHiddenWithMtpBuffer(GptModelInputs& model_input,
                                              ModelBase&      source,
                                              bool            request_actual_rows = false);
    // Normalize the model's optional pre-output-projection MTP buffer into the
    // forward result. Callers then use the regular all_hidden_states ->
    // last_hidden_states hand-off. hidden_rows == 0 means "use the tensor's own
    // row count"; target verify passes the explicit combo row count because a
    // graph replay does not advance the Python-side row counter.
    void
    maybeOverrideLastHiddenWithMtpBuffer(GptModelOutputs& model_output, ModelBase& source, int64_t hidden_rows = 0);

    void maybePrintModelInput(const GptModelInputs& model_input, const std::string& prefix) const;

    absl::Status prefillStep(const std::list<GenerateStreamPtr>& streams,
                             MtpMetricsCollector&                metrics_collector,
                             int64_t                             schedule_time_us);

    absl::Status decodeStep(const std::list<GenerateStreamPtr>& streams, MtpMetricsCollector& metrics_collector);

    // decodeStep helpers — extracted to keep decodeStep readable. Each helper
    // owns a single phase (prepare, forward, broadcast, dispatch) and
    // preserves the original PROFILE_SCOPE labels.
    void waitPreviousBookkeepingBeforeStreamPreparation(const std::list<GenerateStreamPtr>& streams);
    void
    launchTargetVerifyPrepareAsync(const GptModelInputs& model_input, size_t batch_size, bool geometry_ready = false);
    void            launchDraftPrefillPrepareAsync(const GptModelInputs& model_input);
    GptModelOutputs runTargetVerifyForward(GptModelInputs& model_input, const StreamGroups& stream_groups,
                                           const std::function<void()>& before_replay = {});
    absl::Status    runDecodeAlignmentOnly(GptModelInputs& model_input);
    void            debugCheckLinearBlockMapAtKernelRead(const GptModelInputs& model_input,
                                                         const StreamGroups&   stream_groups) const;
    void            broadcastPostRejectionInputs(GptModelInputs& model_input);
    GptModelOutputs runDSparkProposeForward(GptModelInputs&              model_input,
                                           const std::function<void()>& wait_for_kv,
                                           bool                         use_captured_sampler);
    // Pre-norm hidden projection [B*gamma,1], FP32. Undefined in off mode.
    SamplerOutput sampleDSparkDraft(const StreamGroups&  stream_groups,
                                    const torch::Tensor& base_logits,
                                    const torch::Tensor& anchors,
                                    const torch::Tensor& confidence_hidden_logits = torch::Tensor());
    struct DSparkVerifyPlan {
        // -1 means the original full-width path (full budget, or no plan).
        int64_t              draft_budget = -1;
        std::vector<int64_t> stable_order;
        // Adaptive observations preserve proposal row identities even if the
        // scheduler reorders or retires streams before the D2H copy completes.
        std::vector<int64_t>          request_ids;
        int                           budget_per_request = -1;
        std::shared_ptr<torch::Event> start_event;
    };
    DSparkVerifyPlan runDSparkProposal(GptModelInputs&                                  proposal_input,
                                       const StreamGroups&                              stream_groups,
                                       const MtpBatchStreamProcessor::DSparkRoundState& round_state,
                                       SamplerOutput&                                   draft_sampler_output,
                                       int64_t&                                         model_forward_us,
                                       const std::function<void()>&                     wait_for_kv = {},
                                       GptModelOutputs*                                 queued_proposal = nullptr);
    GptModelOutputs  runDraftPrefillForward(GptModelInputs& model_input);
    SpecLogitsVerifyRunner::LaunchResult
         buildSpecLogitsVerifyInline(const std::list<GenerateStreamPtr>& streams,
                                     const torch::Tensor&                draft_tokens,
                                     std::shared_ptr<torch::Event>       draft_tokens_ready_event);
    void collectDecodeMetrics(const StreamGroups&                          stream_groups,
                              torch::Event&                                accept_len_ready_event,
                              const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                              MtpMetricsCollector&                         metrics_collector,
                              int64_t                                      model_forward_us,
                              const torch::Tensor&                         confidence_rates         = torch::Tensor(),
                              const torch::Tensor&                         confidence_valid_lengths = torch::Tensor(),
                              int64_t                                      verify_draft_token_num   = -1,
                              bool                                         accept_packet_ready       = false);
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
                                      const torch::Tensor&                         verify_position_ids,
                                      const torch::Tensor&                         kv_cache_block_id,
                                      const torch::Tensor&                         kv_cache_kernel_block_id,
                                      GptModelOutputs                              draft_prefill_model_output,
                                      SamplerOutput                                draft_prefill_sampler_output,
                                      std::shared_ptr<torch::Event>                rejection_event,
                                      std::shared_ptr<torch::Event>                draft_event,
                                      const torch::Tensor&                         engram_anchor,
                                      torch::Tensor&                               engram_output,
                                      std::function<std::shared_ptr<torch::Event>()>  deferred_verify = {},
                                      int                                            simulated_accept_len = 0,
                                      std::shared_ptr<torch::Event>                   device_kv_ready = {},
                                      MtpBatchStreamProcessor::DSparkRoundState       next_round = {});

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
    void                     collectPendingDecodeMetrics(MtpMetricsCollector& metrics_collector);
    torch::Tensor            snapshotConfidenceValidLengths(const torch::Tensor&                        draft_lengths,
                                                            const SpecLogitsVerifyRunner::LaunchResult& verify_result,
                                                            const c10::Device&                          device,
                                                            torch::Event&                               ready_event);
    DSparkVerifyPlan         prepareDSparkVerifyPlan(const StreamGroups& stream_groups);
    void                     consumeDSparkBudgetObservations();
    void                     stageDSparkBudgetObservation(const DSparkVerifyPlan&       plan,
                                                          const torch::Tensor&          confidence_rates,
                                                          std::shared_ptr<torch::Event> finish_event);
    bool                     stageAcceptLenMetrics(const torch::Tensor& accept_len,
                                                   torch::Event&        accept_len_ready_event,
                                                   size_t               stream_count,
                                                   std::vector<int32_t> row_priorities,
                                                   int64_t              verify_draft_token_num = -1);

    void prepareStreams(const std::list<GenerateStreamPtr>& streams,
                        std::list<GenerateStreamPtr>&       prefill_streams,
                        std::list<GenerateStreamPtr>&       decode_streams);

    // Env-gated stream-async switch. Default off unless
    // RTP_LLM_STREAM_ASYNC=1 is exported at server start.
    bool useStreamAsync() const;
    bool usePpuOverlapScheduler() const;
    bool usePpuCrossRoundOverlap() const;
    std::shared_ptr<torch::Event> stagePpuOutputCopy(std::initializer_list<torch::Tensor*> tensors);
    void deferPpuPrefillOutput(const StreamGroups& stream_groups, std::function<absl::Status()> dispatch);

    // Device-state feature gates. Defaults stay off; each consumer keeps its
    // own runtime guard before taking an async path.
    bool useAsyncDeviceState() const;

    bool useAsyncPrepare() const;

    // Opt-in gate to skip the broad sync at decodeStep start.
    // Device state, epoch-guarded clears, and single-slotted workers preserve
    // correctness while bookkeeping overlaps the next step.
    bool useDropBroadSync() const;

    // Attach next-step device state, then fork a worker that waits on caller-
    // recorded rejection/draft events and runs D2H/specUpdate/KV release off
    // the main thread.
    absl::Status dispatchDecodeAsync(const StreamGroups&                          stream_groups,
                                     const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                     MtpTargetLogprobs                            target_logprobs,
                                     const torch::Tensor&                         verify_position_ids,
                                     const torch::Tensor&                         kv_cache_block_id,
                                     const torch::Tensor&                         kv_cache_kernel_block_id,
                                     MergedOutput                                 draft_prefill_output,
                                     std::shared_ptr<torch::Event>                rejection_event,
                                     std::shared_ptr<torch::Event>                draft_event,
                                     const torch::Tensor&                         engram_anchor,
                                     torch::Tensor&                               engram_output,
                                     std::function<std::shared_ptr<torch::Event>()>  deferred_verify = {},
                                     int                                            simulated_accept_len = 0,
                                     std::shared_ptr<torch::Event>                   device_kv_ready = {},
                                     MtpBatchStreamProcessor::DSparkRoundState       next_round = {});

    // Synchronous dispatch also publishes the same per-stream device state as
    // the async path, using the host seqLength after specUpdate as truth.
    void publishSyncMtpDeviceState(const StreamGroups&                          stream_groups,
                                   const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                   const torch::Tensor&                         verify_position_ids,
                                   const MergedOutput&                          draft_prefill_output);

    static torch::Tensor advanceDSparkPositionIds(const torch::Tensor& verify_position_ids,
                                                  const torch::Tensor& accept_len,
                                                  int64_t              batch_size,
                                                  int64_t              verify_width);

    void releaseAllModelBuffers(const ModelBase* prepared_proposal = nullptr, bool target_buffers_released = false);

private:
    static torch::Tensor snapshotMutableHostInput(const torch::Tensor& tensor, TensorHolder& holder);

    static bool canEarlyReturnTargetOnlyPrefill(int64_t dp_size, bool enable_ffn_disaggregate);
    static bool shouldSkipEmptyDecode(bool streams_empty, bool enable_ffn_disaggregate);
    static bool shouldSyncDecodeInputOnRank0(bool alignment_only);

    // Fence used on the early-return (fake/empty/non-root) paths right before
    // releaseAllModelBuffers(). Warmup keeps the device-wide sync so CUDA errors
    // surface where they happen; serving only needs the previous forward to be
    // done, because TensorHolder keeps the staging tensors alive for two more
    // release points and every real step already synchronizes through its
    // sampler D2H copy.
    void fenceModelBufferRelease();

    void collectPrefillMetrics(const StreamGroups&  stream_groups,
                               MtpMetricsCollector& metrics_collector,
                               int64_t              schedule_time_us,
                               int64_t              model_forward_us);

    GptModelOutputs forwardModel(ModelBase* model, const GptModelInputs& inputs, ModelInputsModelRole role,
                                 const std::function<void()>& before_replay = {});

    std::unique_ptr<ModelBase>                                               model_;
    std::unique_ptr<Sampler>                                                 sampler_;
    std::unique_ptr<MtpBatchStreamProcessor>                                 batch_stream_processor_;
    std::shared_ptr<KVCacheManager>                                          cache_manager_;
    std::shared_ptr<ModelInputsLogger>                                       model_inputs_logger_;
    bool                                                                     enable_ffn_disaggregate_ = false;
    bool                                                                     enable_detail_log_       = false;
    int                                                                      tp_rank_                 = 0;
    ParallelismConfig                                                        parallelism_config_;
    kmonitor::MetricsReporterPtr                                             metrics_reporter_ = nullptr;
    MetricsLoopReporter<RtpLLMTokenPSMetrics, RtpLLMTokenPSMetricsCollector> tps_reporter_;
    WallClockMetricsLoopReporter<RtpLLMWallClockTokenPSMetrics, RtpLLMTokenPSMetricsCollector> wall_tps_reporter_;
    size_t                                                                                     vocab_size_;

    // for mtp
    DataType data_type_;
    size_t   hidden_size_;
    size_t   propose_step_;
    // Fixed-width block diffusion: one draft forward emits gamma proposals;
    // unlike MTP there is no autoregressive draft loop or hidden-state chain.
    bool is_dspark_ = false;
    // Dedicated PREFILL workers only seed DSpARK's draft feature KV and must
    // not construct proposal wrappers or require proposal-only Markov weights.
    bool          dspark_prefill_commit_only_ = false;
    size_t        draft_vocab_size_;
    torch::Tensor dspark_markov_w1_;
    torch::Tensor dspark_markov_w2_;
    // DeepSeek V4.1 only; proposal width stays fixed. Adaptive verification
    // chooses the packed target/commit width independently each round.
    std::string   dspark_confidence_mode_ = "off";
    torch::Tensor dspark_confidence_head_;
    // Independent sigmoid temperature; checkpoint training temperature is unknown.
    double                                             dspark_confidence_temperature_ = 1.0;
    int64_t                                            dspark_verify_budget_          = -1;
    bool                                               dspark_packed_verify_          = false;
    std::unique_ptr<speculative::DSparkAdaptiveBudget> dspark_adaptive_budget_;
    struct DSparkBudgetObservation {
        std::vector<int64_t>          request_ids;
        int                           budget_per_request;
        torch::Tensor                 confidence_cpu;
        std::shared_ptr<torch::Event> start_event;
        std::shared_ptr<torch::Event> finish_event;
        std::shared_ptr<torch::Event> ready_event;
    };
    std::deque<DSparkBudgetObservation> dspark_budget_observations_;
    int64_t                             dspark_last_budget_batch_ = -1;
    int                                 dspark_last_budget_       = -1;
    // The two wrappers keep stable runtime roles. Ordinary MTP uses decode and
    // post-verify prefill roles; DSpARK supplies propose and commit construction
    // parameters to the same two slots.
    std::shared_ptr<ModelBase>                       draft_model_;
    std::shared_ptr<ModelBase>                       sp_prefill_draft_model_;
    std::unique_ptr<speculative::SpeculativeSampler> speculative_sampler_;
    std::unique_ptr<speculative::FastTopKSampler>    fast_topk_sampler_;

    // Keeps async copy source tensors alive across release points.
    TensorHolder buffer_holder_;

    RoleType role_type_;
    std::function<bool()> stop_requested_;
    std::function<void()> stop_observed_;
    // True when any KV-cache group is CacheGroupType::LINEAR (RWKV / Mamba /
    // hybrid linear+full). Per-step state advances every token, so the page
    // table must be re-gathered between draft propose and target verify.
    bool is_linear_attention_model_   = false;
    bool v41_async_cache_reservation_ = false;

    torch::Tensor d2t_map_;

    struct PendingAcceptLenMetrics {
        torch::Tensor                 accept_len_sum_gpu;
        torch::Tensor                 accept_len_sum_cpu;
        torch::Tensor                 accept_len_rows_gpu;
        torch::Tensor                 accept_len_rows_cpu;
        std::vector<int32_t>          accept_len_host_counts;
        torch::Tensor                 confidence_gpu;
        torch::Tensor                 confidence_cpu;
        torch::Tensor                 confidence_lengths_cpu;
        std::vector<torch::Tensor>    host_inputs;
        std::vector<int32_t>          row_priorities;
        std::shared_ptr<torch::Event> ready_event;
        int64_t                       total_stream_num             = 0;
        int64_t                       total_propose_token_num      = 0;
        int64_t                       total_verify_draft_token_num = 0;
    };
    torch::Stream collect_metrics_stream_;
    // Keep each round's budget beside its asynchronous result. A busy metrics
    // stream must neither block Decode nor overwrite an in-flight D2H buffer.
    static constexpr size_t             kMaxPendingAcceptLenMetrics = 8;
    std::deque<PendingAcceptLenMetrics> pending_accept_len_metrics_;

    // Records the most recent forward so an early-return step can wait for it
    // before its buffers are released, without a device-wide sync.
    std::shared_ptr<torch::Event> last_forward_event_;

    AsyncRunner target_verify_prepare_runner_;
    AsyncRunner draft_prefill_prepare_runner_;
    // Declare the worker after its target so destruction joins the worker first.
    std::unique_ptr<SpecLogitsVerifyRunner> spec_logits_verify_runner_;
    AsyncRunner                             spec_logits_verify_async_runner_;

    torch::Stream             dspark_cache_store_sync_stream_;
    torch::Tensor             dspark_cache_store_status_;
    std::function<bool(bool)> dspark_cache_store_status_reducer_for_test_;

    // Bookkeeping worker for stream-async decode dispatch. It owns a CUDA
    // stream + thread and runs D2H/specUpdate/KV release off the main thread.
    // Join it before destroying the models and publication status state.
    AsyncRunner spec_bookkeeping_runner_;
    std::shared_future<std::shared_ptr<torch::Event>> ppu_verify_publication_;
    std::shared_ptr<torch::Event> ppu_verify_ready_;
    struct PreparedDSparkRound {
        MtpBatchStreamProcessor::DSparkRoundState                       inputs;
        std::vector<std::pair<std::weak_ptr<GenerateStream>, uint64_t>> epochs;

        bool matches(const StreamGroups& streams) const;
    };
    PreparedDSparkRound prepared_dspark_round_;
#if USE_PPU
    struct PreparedDSparkVerify {
        GptModelInputs input;
        torch::Tensor  proposals;
        torch::Tensor  anchor_history;
        std::function<void()> install_attention;
        bool matchesHistory(const torch::Tensor& history) const;
        void apply(GptModelInputs& target, torch::Tensor& proposal_tokens);
    };
    struct GuardedDSparkProposal {
        GptModelOutputs               output;
        PreparedDSparkVerify          verify;
        std::optional<GptModelInputs> gathered_input;
        torch::Tensor                 physical;
        torch::Tensor                 kernel;

        bool matchesPages(const StreamGroups& streams) const;
        bool matchesGatheredInput(const StreamGroups& streams) const;
    };
    GuardedDSparkProposal guarded_dspark_proposal_;
#endif
    std::function<void()> deferred_ppu_publication_;
    std::function<void()> deferred_ppu_output_;
    std::optional<torch::Stream> ppu_output_copy_stream_;
    bool ppu_prefill_cross_round_overlap_ = false;
    bool ppu_prefill_cache_store_overlap_ = false;
    bool prefill_cache_store_inflight_    = false;
};
}  // namespace rtp_llm
