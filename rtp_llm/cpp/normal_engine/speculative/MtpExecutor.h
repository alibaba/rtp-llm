#pragma once

#include <functional>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <unordered_map>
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

#if USING_CUDA
#include "rtp_llm/cpp/normal_engine/speculative/MtpDevicePrepareKernels.h"
#endif

namespace rtp_llm {

enum class ModelInputsModelRole;

class ModelInputsLogger;

struct MtpMetricsCollector {
    std::unique_ptr<FrontendMetricsStep<GenerateStreamPtr>> frontend_prefill_step;
    std::unique_ptr<FrontendMetricsStep<GenerateStreamPtr>> frontend_decode_step;
    RtpLLMExecutorMetricsCollector                          executor_collector;
    RtpLLMTokenPSMetricsCollector                           tps_collector;
    RtpLLMSpeculativeEngineMetricsCollector                 sp_engine_collector;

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
                         int32_t                                        kv_cache_group_num = 1,
                         bool                                           warm_up            = false);
    ~MtpExecutor() override;

    absl::Status process(const ScheduleOutput& schedule_output, int64_t schedule_time_us = 0) override;
    absl::Status finish() override;
    HiddenStateCaptureAdmissionResult tryReserveHiddenStateCapture(int64_t request_id, int64_t valid_tokens) override;
    ServingDeviceHealthPtr servingDeviceHealth() const override;

    void setModelForwardCallbacks(std::function<void()> before, std::function<void()> after) {
        before_model_forward_ = std::move(before);
        after_model_forward_  = std::move(after);
    }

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
        fast_topk_sampler_ = std::move(sampler); has_custom_fast_topk_sampler_for_test_ = true;
    }
    void setSpeculativeSampler(std::unique_ptr<speculative::SpeculativeSampler> sampler) {
        speculative_sampler_ = std::move(sampler); has_custom_samplers_for_test_ = true;
    }
    bool draftDistributedArgmaxEnabled() const { return draft_distributed_argmax_enabled_; }
    bool allowDraftDistributedArgmax(const GptModelInputs& model_input) const;
    void setSampler(std::unique_ptr<Sampler> sampler) {
        sampler_ = std::move(sampler); has_custom_samplers_for_test_ = true;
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
    static bool              hasLinearCacheSnapshotCapacity(const std::list<GenerateStreamPtr>& streams, int64_t table_width, int max_accept_length, int seq_size_per_block);

    static bool              hasLinearCacheSnapshotCapacity(const std::list<GenerateStreamPtr>& streams,
                                                            const CacheConfig&                  cache_config,
                                                            int64_t                             physical_width,
                                                            int64_t                             kernel_width,
                                                            int64_t                             max_accept_length);

protected:
    static bool speculativePrefillCPRoleIsValid(const PrefillCPConfig& prefill_cp_config, RoleType role_type);
    static bool v41AsyncCacheReservationAllowed(const std::string& model_type,
                                                RoleType           role_type,
                                                int                tp_size,
                                                bool               linear_attention);
    static std::shared_ptr<torch::Event> bookkeepingReadyEvent(bool v41_async_reservation,
                                                               const std::shared_ptr<torch::Event>& transfer_event,
                                                               const std::shared_ptr<torch::Event>& draft_event);
    static bool                          dsparkDraftGraphAllowed(bool is_dspark, RoleType role_type);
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
    bool finishDSparkPrefillCachePublication(const GptModelInputs&               model_input,
                                             const std::list<GenerateStreamPtr>& streams);

    void maybePrintModelInput(const GptModelInputs& model_input, const std::string& prefix) const;
    void beginProfiledWork();

    absl::Status prefillStep(const std::list<GenerateStreamPtr>& streams,
                             MtpMetricsCollector&                metrics_collector,
                             int64_t                             schedule_time_us);

    absl::Status decodeStep(const std::list<GenerateStreamPtr>& streams, MtpMetricsCollector& metrics_collector);
    std::shared_ptr<RecordedBatch> buildSpVerifyRecord(int64_t record_id, const StreamGroups& groups) const;
    void waitPreviousBookkeepingBeforeStreamPreparation(const std::list<GenerateStreamPtr>& streams);
    void
    launchTargetVerifyPrepareAsync(const GptModelInputs& model_input, size_t batch_size, bool geometry_ready = false);

    struct StagedDraftPrefillPrepare {
        GptModelInputs                model_input_copy;
        std::shared_ptr<torch::Event> input_ready_event;
        ModelBase*                    draft_prefill_model = nullptr;
        bool                          valid               = false;
    };
    StagedDraftPrefillPrepare stageDraftPrefillPrepareAsync(const GptModelInputs& model_input, bool post_rejection = false);
    void                      dispatchStagedDraftPrefillPrepareAsync(StagedDraftPrefillPrepare&& staged);
    // Fork draft prepare only when the attention metadata is already final.
    void launchDraftPrefillPrepareAsync(const GptModelInputs& model_input, bool post_rejection = false);
    GptModelOutputs runTargetVerifyForward(GptModelInputs& model_input, const StreamGroups& stream_groups);
    void broadcastPostRejectionInputs(GptModelInputs& model_input);
    void broadcastPostRejectionInputs(GptModelInputs& model_input, const mtp::PostRejectionSyncOptions& options);
    GptModelOutputs runDSparkProposeForward(GptModelInputs& model_input);
    // Pre-norm hidden projection [B*gamma,1], FP32. Undefined in off mode.
    SamplerOutput sampleDSparkDraft(const StreamGroups&  stream_groups,
                                    const torch::Tensor& base_logits,
                                    const torch::Tensor& anchors,
                                    const torch::Tensor& confidence_hidden_logits = torch::Tensor());
    struct DSparkVerifyPlan {
        // -1 means the original full-width path (full budget, or no plan).
        int64_t                           draft_budget = -1;
        std::optional<DSparkCapacityPlan> capacity;
        std::vector<int64_t>              stable_order;
        // Adaptive observations preserve proposal row identities even if the
        // scheduler reorders or retires streams before the D2H copy completes.
        std::vector<int64_t>          request_ids;
        int                           budget_per_request = -1;
        std::shared_ptr<torch::Event> start_event;
    };
    DSparkVerifyPlan runDSparkProposal(GptModelInputs&         proposal_input,
                                       const StreamGroups&     stream_groups,
                                       const DSparkRoundState& round_state,
                                       SamplerOutput&          draft_sampler_output,
                                       int64_t&                model_forward_us);
    GptModelOutputs  runDraftPrefillForward(GptModelInputs& model_input);
    SpecLogitsVerifyRunner::LaunchResult
         buildSpecLogitsVerifyInline(const std::list<GenerateStreamPtr>& streams,
                                     const torch::Tensor&                draft_tokens,
                                     std::shared_ptr<torch::Event>       ready_ev);
    void collectDecodeMetrics(const StreamGroups&                          stream_groups,
                              torch::Event&                                accept_len_ready_event,
                              const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                              MtpMetricsCollector&                         metrics_collector,
                              int64_t                                      model_forward_us,
                              const torch::Tensor&                         confidence_rates         = torch::Tensor(),
                              const torch::Tensor&                         confidence_valid_lengths = torch::Tensor(),
                              int64_t                                      verify_draft_token_num   = -1);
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
                                      const std::optional<LinearReplayInputs>&     linear_replay,
                                      const std::vector<GenerateStream::LinearReplayRound>& replay_rounds,
                                      std::shared_ptr<torch::Event>                         rejection_event,
                                      std::shared_ptr<torch::Event>                         draft_event,
                                      const torch::Tensor&                                  engram_anchor,
                                      torch::Tensor&                                        engram_output,
                                      std::shared_ptr<RecordedBatch>                        recorded_batch = nullptr,
                                      bool                                                  fixed_width_hidden_rows = false);

    torch::Tensor gatherPreviousTargetTokens(const StreamGroups& stream_groups,
                                             int64_t             batch_size,
                                             bool                use_device_state,
                                             bool&               from_device_state);

    void draftModelDecode(GptModelInputs&             model_input,
                          const StreamGroups&         stream_groups,
                          std::vector<torch::Tensor>& draft_probs_list,
                          torch::Tensor&              draft_token_ids_t,
                          int64_t&                    model_forward_us);

    absl::Status dispatchDecodeOutput(const StreamGroups&                          stream_groups,
                                      const std::list<GenerateStreamPtr>&          streams,
                                      const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                      const torch::Tensor&                         verify_position_ids,
                                      const torch::Tensor&                         kv_cache_block_id,
                                      const torch::Tensor&                         kv_cache_kernel_block_id,
                                      GptModelOutputs                              draft_prefill_model_output,
                                      SamplerOutput                                draft_prefill_sampler_output,
                                      std::shared_ptr<torch::Event>                rejection_event,
                                      std::shared_ptr<torch::Event>                draft_event,
                                      std::shared_ptr<RecordedBatch>               recorded_batch = nullptr,
                                      bool                                         fixed_width_hidden_rows = false);
    void populatePrefillPrefixLengthsHost(const StreamGroups& stream_groups, GptModelInputs& model_input);
    void populatePrefillInputLengthsHost(const StreamGroups& stream_groups, GptModelInputs& model_input);
    void broadcastPrefillHostInputsAndSkipDraft(GptModelInputs& model_input, bool& skip_draft);
    bool canSkipPrefillDraft(const StreamGroups& stream_groups, const GptModelInputs& model_input) const;
    bool useDeviceInput() const;
    bool checkDeviceInput() const;
    void ensureModelInputsOnCuda(GptModelInputs& model_input, const char* tag);
    void checkModelInputsOnCuda(const GptModelInputs& model_input, const char* tag) const;

    AcceptLenMetricsSnapshot consumePendingAcceptLenMetrics(bool wait_for_ready = false);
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
    bool useStreamAsync() const;
    bool useAsyncDeviceState() const;
    bool useAsyncPrepare() const;
    void recordLinearReplayLastUse(const std::vector<GenerateStream::LinearReplayRound>& rounds);
    void publishLinearReplayWindows(const StreamGroups&                                   stream_groups,
                                    const LinearReplayInputs&                             replay,
                                    const std::vector<GenerateStream::LinearReplayRound>& rounds,
                                    const torch::Tensor&                                  accept_lengths);
    // Opt-in to overlap post-rejection draft prepare with the TP broadcast
    // when an earlier prepare was not launched.
    // Enable with RTP_LLM_MTP_ASYNC_DRAFT_PREPARE_POST_REJECTION=1.
    bool useAsyncDraftPreparePostRejection() const;

    // Opt-in gate to skip the broad sync at decodeStep start.
    // Device state, epoch-guarded clears, and single-slotted workers preserve
    // correctness while bookkeeping overlaps the next step.
    bool useDropBroadSync() const;

    // Attach next-step device state, then fork a worker that waits on caller-
    // recorded rejection/draft events and runs D2H/specUpdate/KV release off
    // the main thread.
    absl::Status dispatchDecodeAsync(const StreamGroups&                                   stream_groups,
                                     const speculative::SpeculativeSamplerOutput&          spec_decode_output,
                                     MtpTargetLogprobs                                     target_logprobs,
                                     const torch::Tensor&                                  verify_position_ids,
                                     const torch::Tensor&                                  kv_cache_block_id,
                                     const torch::Tensor&                                  kv_cache_kernel_block_id,
                                     MergedOutput                                          draft_prefill_output,
                                     const std::optional<LinearReplayInputs>&              linear_replay,
                                     const std::vector<GenerateStream::LinearReplayRound>& replay_rounds,
                                     std::shared_ptr<torch::Event>                         rejection_event,
                                     std::shared_ptr<torch::Event>                         draft_event,
                                     const torch::Tensor&                                  engram_anchor,
                                     torch::Tensor&                                        engram_output,
                                     bool                                                  fixed_width_hidden_rows = false);

    absl::Status dispatchDecodeAsync(const StreamGroups&                          stream_groups,
                                     const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                     const torch::Tensor&                         verify_position_ids,
                                     const torch::Tensor&                         kv_cache_block_id,
                                     const torch::Tensor&                         kv_cache_kernel_block_id,
                                     MergedOutput                                 draft_prefill_output,
                                     std::shared_ptr<torch::Event>                rejection_event,
                                     std::shared_ptr<torch::Event>                draft_event,
                                     bool                                         fixed_width_hidden_rows = false);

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
    static void synchronizeTpFollowerDraftExitStream(const c10::Stream& stream);
    void deferTpFollowerExitSync(const c10::Stream& stream);
    void flushPendingTpFollowerExit(bool release_buffers = true);
    void releaseAllModelBuffers();

private:
    static torch::Tensor snapshotMutableHostInput(const torch::Tensor& tensor, TensorHolder& holder);

    static bool canEarlyReturnTargetOnlyPrefill(int64_t dp_size);
    static bool shouldSkipEmptyDecode(bool streams_empty);

    // Fence used on the early-return (fake/empty/non-root) paths right before
    // releaseAllModelBuffers(). Warmup keeps the device-wide sync so CUDA errors
    // surface where they happen; serving only needs the previous forward to be
    // done, because TensorHolder keeps the staging tensors alive for two more
    // release points and every real step already synchronizes through its
    // sampler D2H copy.
    void fenceModelBufferRelease();
    speculative::SpeculativeSamplingParams gatherSpeculativeSamplingParamsPinned(const std::list<GenerateStreamPtr>& streams);
    speculative::SpeculativeSamplingParams gatherGreedyForceAcceptParamsPinned(const std::list<GenerateStreamPtr>& streams);
    static speculative::SpeculativeSamplingParams gatherSpeculativeSamplingParams(const std::list<GenerateStreamPtr>& streams);
    void collectPrefillMetrics(const StreamGroups&  stream_groups,
                               MtpMetricsCollector& metrics_collector,
                               int64_t              schedule_time_us,
                               int64_t              model_forward_us);
    GptModelOutputs forwardModel(ModelBase* model, const GptModelInputs& inputs, ModelInputsModelRole role);

    std::unique_ptr<ModelBase>                                               model_;
    std::unique_ptr<Sampler>                                                 sampler_;
    std::unique_ptr<MtpBatchStreamProcessor>                                 batch_stream_processor_;
    std::shared_ptr<KVCacheManager>                                          cache_manager_;
    std::shared_ptr<ModelInputsLogger>                                       model_inputs_logger_;
    bool                                                                     enable_detail_log_ = false;
    int                                                                      tp_rank_           = 0;
    ParallelismConfig                                                        parallelism_config_;
    kmonitor::MetricsReporterPtr                                             metrics_reporter_ = nullptr;
    MetricsLoopReporter<RtpLLMTokenPSMetrics, RtpLLMTokenPSMetricsCollector> tps_reporter_;
    WallClockMetricsLoopReporter<RtpLLMWallClockTokenPSMetrics, RtpLLMTokenPSMetricsCollector> wall_tps_reporter_;
    size_t                                                                                     vocab_size_;
    DataType data_type_;
    size_t   mtp_input_hidden_size_;
    size_t   propose_step_;
    // Fixed-width block diffusion: one draft forward emits gamma proposals;
    // unlike MTP there is no autoregressive draft loop or hidden-state chain.
    bool is_dspark_      = false;
    bool is_block_draft_ = false;
    bool is_dflash_      = false;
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
    std::shared_ptr<ModelBase>                       seed_decode_draft_model_;
    bool                                             mtp_indexer_share_enabled_ = false;
    int64_t                                          mtp_indexer_topk_          = 0;
    std::shared_ptr<ModelBase>                       sp_prefill_draft_model_;
    std::unique_ptr<speculative::SpeculativeSampler> speculative_sampler_;
    std::unique_ptr<speculative::FastTopKSampler>    fast_topk_sampler_;
    TensorHolder buffer_holder_;
    bool     warm_up_;
    RoleType role_type_;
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
    AsyncRunner spec_bookkeeping_runner_;
    torch::Stream             dspark_cache_store_sync_stream_;
    torch::Tensor             dspark_cache_store_status_;
    std::function<bool(bool)> dspark_cache_store_status_reducer_for_test_;
    std::function<void()>     before_model_forward_;
    std::function<void()>     after_model_forward_;
    bool                      profile_work_started_ = false;
    torch::Tensor prefill_token_ids_pinned_buf_, prefill_success_pinned_buf_, greedy_argmax_ws_buf_;
    std::shared_ptr<torch::Event> prefill_target_sample_ready_event_, prefill_target_d2h_ready_event_, pending_tp_follower_exit_event_;
    bool has_pending_tp_follower_exit_ = false,
         has_custom_samplers_for_test_ = false, has_custom_fast_topk_sampler_for_test_ = false, draft_distributed_argmax_enabled_ = true;
    std::vector<torch::Tensor> spec_do_sample_pinned_slots_, spec_force_accept_pinned_slots_;
    size_t spec_sampling_pinned_cursor_ = 0;
    std::optional<bool> force_device_input_for_test_, force_async_prepare_for_test_, force_stream_async_for_test_,
                        force_async_device_state_for_test_, force_drop_broad_sync_for_test_;
#if USING_CUDA
    mtp_device_kernels::MtpPinnedScratchPool pinned_scratch_;
#endif
    std::optional<c10::Device> pending_tp_follower_exit_device_;
};
}  // namespace rtp_llm
