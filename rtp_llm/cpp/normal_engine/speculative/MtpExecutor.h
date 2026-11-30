#pragma once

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
#include "rtp_llm/cpp/models/eplb/ExpertBalancer.h"
#include "rtp_llm/cpp/normal_engine/speculative/MtpBatchStreamProcessor.h"
#include "rtp_llm/cpp/engine_base/ProposeModelEngineInitParams.h"
#include "rtp_llm/cpp/models/ModelTypes.h"
#include "rtp_llm/cpp/normal_engine/AsyncRunner.h"
#include "rtp_llm/cpp/models/logits_processor/SpecLogitsVerifyRunner.h"
#include "rtp_llm/cpp/normal_engine/speculative/SpeculativeSampler.h"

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
    bool         updateEplbConfig(const EPLBConfig& config) override;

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
        fast_topk_sampler_                     = std::move(sampler);
        has_custom_fast_topk_sampler_for_test_ = true;
    }

    void setSpeculativeSampler(std::unique_ptr<speculative::SpeculativeSampler> sampler) {
        speculative_sampler_         = std::move(sampler);
        has_custom_samplers_for_test_ = true;
    }

    using DeferredGdnCommitHook = std::function<void(
        const torch::Tensor& accept_len, const torch::Tensor& seq_len_plus_1, const torch::Tensor& block_map, int64_t sbp, bool write_to_spec_slot)>;

    void setDeferredGdnCommitHookForTest(DeferredGdnCommitHook hook) {
        deferred_gdn_commit_hook_for_test_ = std::move(hook);
    }

    void setDeferredLinearScratchEnabledForTest(bool enabled) {
        deferred_linear_scratch_enabled_ = enabled;
    }

    size_t greedyFastPathBookkeepingSkipCountForTest() const {
        return greedy_fast_path_bookkeeping_skip_count_for_test_;
    }

    size_t mergedVerifyDraftGraphCountForTest() const {
        return merged_verify_draft_graph_count_for_test_;
    }

    void setEnableMergedVerifyDraftGraphForTest(bool enabled) {
        sp_config_.enable_merged_verify_draft_graph = enabled;
    }

    bool draftDistributedArgmaxEnabled() const {
        return draft_distributed_argmax_enabled_;
    }

    bool optPostRejectBroadcastEnabled() const {
        return opt_post_reject_broadcast_enabled_;
    }

    bool allowDraftDistributedArgmax(const GptModelInputs& model_input) const;

    void setSampler(std::unique_ptr<Sampler> sampler) {
        sampler_                     = std::move(sampler);
        has_custom_samplers_for_test_ = true;
    }

    // Test hook: if set, used to create target model when py_model is None.
    using ModelFactory = std::function<std::unique_ptr<ModelBase>(const GptModelInitParams&)>;
    static ModelFactory test_target_model_factory;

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
    static std::shared_ptr<const DenseWeights>
    maybeQuantizeDraftLmHeadW4a8Mxfp4(const std::shared_ptr<const DenseWeights>& lm_head);
    static std::shared_ptr<const DenseWeights>
    maybeQuantizeDraftLmHeadRowwiseFp8(const std::shared_ptr<const DenseWeights>& lm_head);

    static bool              hasLinearCacheSnapshotCapacity(const std::list<GenerateStreamPtr>& streams,
                                                            const CacheConfig&                  cache_config,
                                                            const std::vector<CacheGroupType>&  group_types,
                                                            int64_t                             physical_width,
                                                            int64_t                             kernel_width,
                                                            int64_t                             max_accept_length,
                                                            bool deferred_linear_scratch = false);

protected:
    static bool speculativePrefillCPRoleIsValid(const PrefillCPConfig& prefill_cp_config, RoleType role_type);
    static bool dsparkDraftGraphAllowed(bool is_dspark, RoleType role_type);
    struct AcceptLenMetricsSnapshot {
        int64_t total_accept_len        = 0;
        int64_t total_stream_num        = 0;
        int64_t total_propose_token_num = 0;
        // Per-priority accept counts derived from the same staged accept_len
        // rows as total_accept_len, so the bucket sums match it exactly.
        std::map<int32_t, int64_t> accept_len_by_priority;
        bool                       valid = false;
    };

    bool isTpRank0() const;
    bool finishDSparkPrefillCachePublication(const GptModelInputs&               model_input,
                                             const std::list<GenerateStreamPtr>& streams);

    bool                reduceSpeculativeTargetPrepareStatus(bool local_ok);
    static bool         asyncPrepareAllowed(bool requested, bool target_commit_hooks);
    static absl::Status validateSpeculativeTargetExecutionPolicy(bool target_commit_hooks, bool eplb_enabled);
    bool                speculativeTargetTransactionsEnabled() const;
    absl::Status        rendezvousSpeculativeTargetPhaseStatus(const absl::Status& local_status, const char* phase);
    absl::Status        rendezvousSpeculativeTargetSamplingStatus(const absl::Status& local_status);
    absl::Status        prepareAndCommitSpeculativeTargetState(torch::Tensor& accept_len,
                                                               size_t         batch_size,
                                                               bool           is_fake_stream        = false,
                                                               bool*          accept_len_synced_out = nullptr);
    absl::Status        commitDeferredGdnState(torch::Tensor&        accept_len,
                                               const GptModelInputs& model_input,
                                               size_t                batch_size,
                                               bool*                 accept_len_synced_out = nullptr);
    void                ensureGdnCommitSyncState(int device_idx);
    void                waitGdnCommitOnCurrentStream();
    void                synchronizeGdnCommitHost();
    void                rollbackSpeculativeTargetStateOrFailStop(const char* phase);
    void                rollbackSpeculativeTargetStateBestEffort(const char* phase) noexcept;

    void maybePrintModelInput(const GptModelInputs& model_input, const std::string& prefix) const;
    void beginProfiledWork();

    absl::Status prefillStep(const std::list<GenerateStreamPtr>& streams,
                             MtpMetricsCollector&                metrics_collector,
                             int64_t                             schedule_time_us);

    absl::Status decodeStep(const std::list<GenerateStreamPtr>& streams, MtpMetricsCollector& metrics_collector);

    // Phase-2 speculative recording: build the sp_verify record rows (one per
    // request slot, decode streams first then context streams to match
    // updateStreams timing slices). q_len is the verify width constant;
    // kv_len/accept_len are backfilled at dispatch via RecordedTokenTiming.
    // Must run after waitPreviousBookkeepingBeforeStreamPreparation (stream
    // state stable). Throws on stream-state anomalies; caller contains it.
    std::shared_ptr<RecordedBatch> buildSpVerifyRecord(int64_t             record_id,
                                                       const StreamGroups& groups,
                                                       size_t              effective_propose_step = 0) const;

    // decodeStep helpers — extracted to keep decodeStep readable. Each helper
    // owns a single phase (prepare, forward, broadcast, dispatch) and
    // preserves the original PROFILE_SCOPE labels.
    void waitPreviousBookkeepingBeforeStreamPreparation(const std::list<GenerateStreamPtr>& streams);
    void launchTargetVerifyPrepareAsync(const GptModelInputs& model_input,
                                        size_t                batch_size,
                                        size_t                effective_propose_step = 0);

    struct StagedDraftPrefillPrepare {
        GptModelInputs                model_input_copy;
        std::shared_ptr<torch::Event> input_ready_event;
        ModelBase*                    draft_prefill_model = nullptr;
        bool                          valid               = false;
    };

    StagedDraftPrefillPrepare stageDraftPrefillPrepareAsync(const GptModelInputs& model_input,
                                                            bool                  post_rejection         = false,
                                                            size_t                effective_propose_step = 0);
    void                      dispatchStagedDraftPrefillPrepareAsync(StagedDraftPrefillPrepare&& staged);
    // post_rejection=true forks with the final post-commit input, which is
    // safe under speculative target hooks; the default pre-rejection fork
    // keeps its historical useAsyncPrepare() gate.
    void            launchDraftPrefillPrepareAsync(const GptModelInputs& model_input,
                                                   bool                  post_rejection         = false,
                                                   size_t                effective_propose_step = 0);
    GptModelOutputs runTargetVerifyForward(GptModelInputs& model_input, const StreamGroups& stream_groups);
    void            debugCheckLinearBlockMapAtKernelRead(const GptModelInputs& model_input,
                                                         const StreamGroups&   stream_groups) const;
    void            broadcastPostRejectionInputs(GptModelInputs& model_input);
    void            broadcastPostRejectionInputs(GptModelInputs&                      model_input,
                                                 const mtp::PostRejectionSyncOptions& options);
    GptModelOutputs runDSparkProposeForward(GptModelInputs& model_input);
    SamplerOutput   sampleDSparkDraft(const StreamGroups&  stream_groups,
                                      const torch::Tensor& base_logits,
                                      const torch::Tensor& anchors);
    void            runDSparkProposal(GptModelInputs&              proposal_input,
                                      const StreamGroups&          stream_groups,
                                      const mtp::DSparkRoundState& round_state,
                                      SamplerOutput&               draft_sampler_output,
                                      int64_t&                     model_forward_us);
    GptModelOutputs runDraftPrefillForward(GptModelInputs& model_input);
    bool            tryExecuteMergedVerifyAndDraftPrefillGraph(const std::list<GenerateStreamPtr>&    streams,
                                                                 const StreamGroups&                    stream_groups,
                                                                 GptModelInputs&                        model_input,
                                                                 const SamplerOutput&                   draft_sampler_output,
                                                                 const torch::Tensor&                   draft_token_ids_t,
                                                                 size_t                                 batch_size,
                                                                 size_t                                 effective_propose_step,
                                                                 bool                                   spec_logits_processor_present,
                                                                 bool                                   prev_bookkeeping_synced_for_spec_logits,
                                                                 speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                                                 GptModelOutputs&                       draft_prefill_model_output,
                                                                 SamplerOutput&                         draft_prefill_sampler_output,
                                                                 torch::Tensor&                         hidden_states_d_t,
                                                                 torch::Event&                          accept_len_ready_event,
                                                                 int64_t&                               model_forward_us,
                                                                 absl::Status&                          out_status);
    SpecLogitsVerifyRunner::LaunchResult
                 buildSpecLogitsVerifyInline(const std::list<GenerateStreamPtr>& streams,
                                             const torch::Tensor&                draft_tokens,
                                             std::shared_ptr<torch::Event>       draft_tokens_ready_event,
                                             size_t                              effective_propose_step = 0);
    void         collectDecodeMetrics(const StreamGroups&                          stream_groups,
                                      torch::Event&                                accept_len_ready_event,
                                      const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                      MtpMetricsCollector&                         metrics_collector,
                                      int64_t                                      model_forward_us,
                                      size_t                                       effective_propose_step = 0);
    std::shared_ptr<MtpTargetLogprobs>
                 launchEarlyMtpTargetLogprobsFinalize(const StreamGroups&                          stream_groups,
                                                      const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                                      MtpTargetLogprobs                            target_logprobs,
                                                      std::shared_ptr<torch::Event>                rejection_event,
                                                      size_t effective_propose_step = 0);
    void         finishEarlyMtpTargetLogprobsFinalize(std::shared_ptr<MtpTargetLogprobs>& early_finalize_state,
                                                      MtpTargetLogprobs&                  target_logprobs);
    absl::Status dispatchDecodeOutput(const StreamGroups&                          stream_groups,
                                      const std::list<GenerateStreamPtr>&          streams,
                                      const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                                      const torch::Tensor&                         verify_position_ids,
                                      const torch::Tensor&                         kv_cache_block_id,
                                      const torch::Tensor&                         kv_cache_kernel_block_id,
                                      GptModelOutputs                              draft_prefill_model_output,
                                      SamplerOutput                                draft_prefill_sampler_output,
                                      const std::optional<LinearReplayInputs>&     linear_replay,
                                      const std::vector<GenerateStream::LinearReplayRound>& replay_rounds,
                                      std::shared_ptr<torch::Event>                rejection_event,
                                      std::shared_ptr<torch::Event>                draft_event,
                                      std::shared_ptr<RecordedBatch>               recorded_batch          = nullptr,
                                      MtpTargetLogprobs                            target_logprobs         = {},
                                      size_t                                       effective_propose_step  = 0,
                                      bool                                         fixed_width_hidden_rows = false);

    torch::Tensor gatherPreviousTargetTokens(const StreamGroups& stream_groups,
                                             int64_t             batch_size,
                                             bool                use_device_state,
                                             bool&               from_device_state);

    void draftModelDecode(GptModelInputs&             model_input,
                          const StreamGroups&         stream_groups,
                          std::vector<torch::Tensor>& draft_probs_list,
                          torch::Tensor&              draft_token_ids_t,
                          int64_t&                    model_forward_us,
                          size_t                      effective_propose_step = 0);

    void populatePrefillPrefixLengthsHost(const StreamGroups& stream_groups, GptModelInputs& model_input);
    void populatePrefillInputLengthsHost(const StreamGroups& stream_groups, GptModelInputs& model_input);
    void broadcastPrefillPrefixLengthsHostIfNeeded(GptModelInputs& model_input);
    void broadcastPrefillHostInputsAndSkipDraft(GptModelInputs& model_input, bool& skip_draft);
    bool canSkipPrefillDraft(const StreamGroups& stream_groups, const GptModelInputs& model_input) const;

    bool useDeviceInput() const;
    bool checkDeviceInput() const;
    void ensureModelInputsOnCuda(GptModelInputs& model_input, const char* tag);
    void checkModelInputsOnCuda(const GptModelInputs& model_input, const char* tag) const;

    AcceptLenMetricsSnapshot consumePendingAcceptLenMetrics();
    void                     stageAcceptLenMetrics(const torch::Tensor& accept_len,
                                                   torch::Event&        accept_len_ready_event,
                                                   size_t               stream_count,
                                                   std::vector<int32_t> row_priorities,
                                                   size_t               effective_propose_step = 0);

    void prepareStreams(const std::list<GenerateStreamPtr>& streams,
                        std::list<GenerateStreamPtr>&       prefill_streams,
                        std::list<GenerateStreamPtr>&       decode_streams);

    // Env-gated stream-async switch. Default off unless
    // RTP_LLM_STREAM_ASYNC=1 is exported at server start.
    bool useStreamAsync() const;

    // Device-state feature gates. Defaults stay off; each consumer keeps its
    // own runtime guard before taking an async path.
    bool useAsyncDeviceState() const;

    bool useAsyncPrepare() const;
    void recordLinearReplayLastUse(const std::vector<GenerateStream::LinearReplayRound>& rounds);
    void publishLinearReplayWindows(const StreamGroups&                                   stream_groups,
                                    const LinearReplayInputs&                             replay,
                                    const std::vector<GenerateStream::LinearReplayRound>& rounds,
                                    const torch::Tensor&                                  accept_lengths,
                                    size_t                                                effective_propose_step = 0);

    // Opt-in gate for the post-rejection draft-prefill prepare fork. The
    // forked input is final (post-commit), so the hooks-mode restriction of
    // useAsyncPrepare() does not apply. Keep synchronous preparation by default
    // until the shared speculative path is qualified; read once at first use.
    // Enable with RTP_LLM_MTP_ASYNC_DRAFT_PREPARE_POST_REJECTION=1.
    bool useAsyncDraftPreparePostRejection() const;

    // Opt-in gate to skip the broad sync at decodeStep start.
    // Device state, epoch-guarded clears, and single-slotted workers preserve
    // correctness while bookkeeping overlaps the next step.
    bool useDropBroadSync() const;

    // Attach next-step device state, then fork a worker that waits on caller-
    // recorded rejection/draft events and runs D2H/specUpdate/KV release off
    // the main thread.
    absl::Status dispatchDecodeAsync(const StreamGroups&                          stream_groups,
                                     const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                     const torch::Tensor&                         verify_position_ids,
                                     const torch::Tensor&                         kv_cache_block_id,
                                     const torch::Tensor&                         kv_cache_kernel_block_id,
                                     MergedOutput                                 draft_prefill_output,
                                     const std::optional<LinearReplayInputs>&              linear_replay,
                                     const std::vector<GenerateStream::LinearReplayRound>& replay_rounds,
                                     std::shared_ptr<torch::Event>                rejection_event,
                                     std::shared_ptr<torch::Event>                draft_event,
                                     MtpTargetLogprobs                            target_logprobs         = {},
                                     size_t                                       effective_propose_step  = 0,
                                     bool                                         fixed_width_hidden_rows = false);

    absl::Status dispatchDecodeAsync(const StreamGroups&                          stream_groups,
                                     const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                     const torch::Tensor&                         verify_position_ids,
                                     const torch::Tensor&                         kv_cache_block_id,
                                     const torch::Tensor&                         kv_cache_kernel_block_id,
                                     MergedOutput                                 draft_prefill_output,
                                     std::shared_ptr<torch::Event>                rejection_event,
                                     std::shared_ptr<torch::Event>                draft_event,
                                     size_t                                       effective_propose_step  = 0,
                                     bool                                         fixed_width_hidden_rows = false) {
        return dispatchDecodeAsync(stream_groups,
                                   spec_decode_output,
                                   verify_position_ids,
                                   kv_cache_block_id,
                                   kv_cache_kernel_block_id,
                                   std::move(draft_prefill_output),
                                   std::nullopt,
                                   {},
                                   std::move(rejection_event),
                                   std::move(draft_event),
                                   {},
                                   effective_propose_step,
                                   fixed_width_hidden_rows);
    }

    // Synchronous dispatch also publishes the same per-stream device state as
    // the async path, using the host seqLength after specUpdate as truth.
    void publishSyncMtpDeviceState(const StreamGroups&                          stream_groups,
                                   const speculative::SpeculativeSamplerOutput& spec_decode_output,
                                   const torch::Tensor&                         verify_position_ids,
                                   const MergedOutput&                          draft_prefill_output,
                                   size_t                                       effective_propose_step = 0);

    static torch::Tensor advanceDSparkPositionIds(const torch::Tensor& verify_position_ids,
                                                  const torch::Tensor& accept_len,
                                                  int64_t              batch_size,
                                                  int64_t              verify_width);

    void releaseAllModelBuffers();

private:
    speculative::SpeculativeSamplingParams
    gatherSpeculativeSamplingParamsPinned(const std::list<GenerateStreamPtr>& streams);
    static speculative::SpeculativeSamplingParams
                         gatherSpeculativeSamplingParams(const std::list<GenerateStreamPtr>& streams);
    static torch::Tensor snapshotMutableHostInputToCuda(const torch::Tensor& tensor, TensorHolder& holder);

    static bool canEarlyReturnTargetOnlyPrefill(int64_t dp_size);
    static bool shouldSkipEmptyDecode(bool streams_empty);

    void collectPrefillMetrics(const StreamGroups&  stream_groups,
                               MtpMetricsCollector& metrics_collector,
                               int64_t              schedule_time_us,
                               int64_t              model_forward_us);

    GptModelOutputs forwardModel(ModelBase*            model,
                                 const GptModelInputs& inputs,
                                 ModelInputsModelRole  role,
                                 bool                  allow_decode_continuation = false);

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
    std::shared_ptr<ExpertBalancer>                                                            expert_balancer_;
    size_t                                                                                     vocab_size_;

    // for mtp
    DataType                   data_type_;
    size_t                     mtp_input_hidden_size_;
    size_t                     propose_step_;
    SpeculativeExecutionConfig sp_config_;

    size_t resolveEffectiveProposeStep(size_t batch_size) const {
        if (is_block_draft_ || propose_step_ <= 1) {
            return propose_step_;
        }
        const size_t resolved = sp_config_.resolveProposeStepForBatchSize(batch_size);
        return std::clamp<size_t>(resolved, 2, propose_step_);
    }
    // Fixed-width block diffusion: one draft forward emits gamma proposals;
    // unlike MTP there is no autoregressive draft loop or hidden-state chain.
    bool is_block_draft_ = false;
    bool is_dflash_      = false;
    // Dedicated PREFILL workers only seed DSpARK's draft feature KV and must
    // not construct proposal wrappers or require proposal-only Markov weights.
    bool          dspark_prefill_commit_only_ = false;
    size_t        draft_vocab_size_;
    torch::Tensor dspark_markov_w1_;
    torch::Tensor dspark_markov_w2_;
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

    // Keeps async copy source tensors alive across release points.
    TensorHolder buffer_holder_;

    bool     warm_up_;
    RoleType role_type_;
    // True when any KV-cache group is CacheGroupType::LINEAR (RWKV / Mamba /
    // hybrid linear+full). Per-step state advances every token, so the page
    // table must be re-gathered between draft propose and target verify.
    bool is_linear_attention_model_ = false;

    torch::Tensor d2t_map_;

    torch::Stream collect_metrics_stream_;
    // Pre-allocated pinned CPU staging buffer + reusable CUDA event for async
    // accept_len D2H metrics (zero GPU cast/reduction kernels on stream 44).
    torch::Tensor                 metrics_accept_len_pinned_buf_;
    torch::Tensor                 metrics_accept_len_rows_cpu_;
    std::vector<int32_t>          metrics_accept_len_row_priorities_;
    std::shared_ptr<torch::Event> metrics_accept_len_ready_event_;
    bool                          metrics_accept_len_has_pending_       = false;
    bool                          metrics_accept_len_event_recorded_    = false;
    int64_t                       metrics_accept_len_stream_num_        = 0;
    int64_t                       metrics_accept_len_propose_token_num_ = 0;

    // Reusable pinned host staging buffers for synchronous prefill dispatch.
    torch::Tensor prefill_token_ids_pinned_buf_;
    torch::Tensor prefill_success_pinned_buf_;
    std::vector<torch::Tensor>      spec_do_sample_pinned_slots_;
    std::vector<torch::Tensor>      spec_force_accept_pinned_slots_;
    size_t                          spec_sampling_pinned_cursor_ = 0;
    std::shared_ptr<torch::Event>   prefill_target_sample_ready_event_;
    std::shared_ptr<torch::Event>   prefill_target_d2h_ready_event_;
    std::optional<bool>             force_device_input_for_test_;
    std::optional<bool>             force_async_prepare_for_test_;
    std::optional<bool>             force_stream_async_for_test_;
    std::optional<bool>             force_async_device_state_for_test_;
    std::optional<bool>             force_drop_broad_sync_for_test_;
#if USING_CUDA
    mtp_device_kernels::MtpPinnedScratchPool pinned_scratch_;
#endif
    size_t               greedy_fast_path_bookkeeping_skip_count_for_test_ = 0;
    size_t               merged_verify_draft_graph_count_for_test_      = 0;
    torch::Tensor        greedy_argmax_ws_buf_;
#if USING_CUDA
    struct MergedVerifyDraftGraphKey {
        int64_t target_graph_key = 0;
        int64_t draft_graph_key  = 0;
        int32_t batch_size       = 0;
        int32_t verify_width     = 0;
        size_t  vocab_size       = 0;
        bool    use_mtp_hidden   = false;
        bool    has_d2t          = false;

        bool operator==(const MergedVerifyDraftGraphKey& o) const noexcept {
            return target_graph_key == o.target_graph_key && draft_graph_key == o.draft_graph_key
                   && batch_size == o.batch_size && verify_width == o.verify_width && vocab_size == o.vocab_size
                   && use_mtp_hidden == o.use_mtp_hidden && has_d2t == o.has_d2t;
        }
    };

    struct MergedVerifyDraftGraphKeyHash {
        size_t operator()(const MergedVerifyDraftGraphKey& k) const noexcept {
            uint64_t h = static_cast<uint64_t>(k.target_graph_key) * 0x9e3779b97f4a7c15ULL;
            h ^= static_cast<uint64_t>(k.draft_graph_key) + (h << 6) + (h >> 2);
            h ^= static_cast<uint64_t>(k.batch_size) * 0xbf58476d1ce4e5b9ULL;
            h ^= static_cast<uint64_t>(k.verify_width) * 0x94d049bb133111ebULL;
            h ^= static_cast<uint64_t>(k.vocab_size) + static_cast<uint64_t>(k.use_mtp_hidden) * 3ULL
                 + static_cast<uint64_t>(k.has_d2t) * 7ULL;
            return static_cast<size_t>(h);
        }
    };

    struct MergedVerifyDraftGraphInstance {
        enum class ForceState : uint8_t { UNKNOWN = 0, ALL_ZERO = 1, ALL_ONE = 2, MIXED = 3 };

        cudaGraphExec_t graph_exec{nullptr};
        cudaGraph_t     cached_target_raw_graph{nullptr};
        cudaGraph_t     cached_draft_raw_graph{nullptr};
        const void*     cached_target_hidden_ptr{nullptr};
        const void*     cached_draft_hidden_ptr{nullptr};
        const int32_t*  cached_draft_input_ids_ptr{nullptr};
        const int32_t*  cached_draft_lm_idx_ptr{nullptr};
        ForceState      force_state{ForceState::UNKNOWN};

        torch::Tensor draft_tokens_buf;
        torch::Tensor force_mask_buf;
        torch::Tensor target_token_ids_buf;
        torch::Tensor target_argmax_ws_buf;
        torch::Tensor accept_tokens_buf;
        torch::Tensor accept_len_buf;
        torch::Tensor draft_sample_tok_buf;
        torch::Tensor draft_sample_ws_buf;
        torch::Tensor d2t_keepalive;

        MergedVerifyDraftGraphInstance()                                               = default;
        MergedVerifyDraftGraphInstance(const MergedVerifyDraftGraphInstance&)            = delete;
        MergedVerifyDraftGraphInstance& operator=(const MergedVerifyDraftGraphInstance&) = delete;
        MergedVerifyDraftGraphInstance(MergedVerifyDraftGraphInstance&& o) noexcept {
            *this = std::move(o);
        }
        MergedVerifyDraftGraphInstance& operator=(MergedVerifyDraftGraphInstance&& o) noexcept {
            if (this != &o) {
                destroy();
                graph_exec                 = std::exchange(o.graph_exec, nullptr);
                cached_target_raw_graph    = o.cached_target_raw_graph;
                cached_draft_raw_graph     = o.cached_draft_raw_graph;
                cached_target_hidden_ptr   = o.cached_target_hidden_ptr;
                cached_draft_hidden_ptr    = o.cached_draft_hidden_ptr;
                cached_draft_input_ids_ptr = o.cached_draft_input_ids_ptr;
                cached_draft_lm_idx_ptr    = o.cached_draft_lm_idx_ptr;
                force_state                = o.force_state;
                draft_tokens_buf           = std::move(o.draft_tokens_buf);
                force_mask_buf             = std::move(o.force_mask_buf);
                target_token_ids_buf       = std::move(o.target_token_ids_buf);
                target_argmax_ws_buf       = std::move(o.target_argmax_ws_buf);
                accept_tokens_buf          = std::move(o.accept_tokens_buf);
                accept_len_buf             = std::move(o.accept_len_buf);
                draft_sample_tok_buf       = std::move(o.draft_sample_tok_buf);
                draft_sample_ws_buf        = std::move(o.draft_sample_ws_buf);
                d2t_keepalive              = std::move(o.d2t_keepalive);
            }
            return *this;
        }
        void destroy() noexcept {
            if (graph_exec != nullptr) {
                cudaGraphExecDestroy(graph_exec);
                graph_exec = nullptr;
            }
        }
        ~MergedVerifyDraftGraphInstance() {
            destroy();
        }
    };

    std::unordered_map<MergedVerifyDraftGraphKey, MergedVerifyDraftGraphInstance, MergedVerifyDraftGraphKeyHash>
        merged_verify_draft_graphs_;
#endif

    AsyncRunner target_verify_prepare_runner_;
    AsyncRunner draft_prefill_prepare_runner_;
    // True between the post-rejection prepare fork and runDraftPrefillForward:
    // the forked worker already prepared the final input, so the hooks-mode
    // synchronous rebuild inside the forward is skipped for that call only.
    bool draft_prefill_prepare_forked_ = false;
    // Declare the worker after its target so destruction joins the worker first.
    std::unique_ptr<SpecLogitsVerifyRunner> spec_logits_verify_runner_;
    AsyncRunner                             spec_logits_verify_async_runner_;

    // Declare GDN sync state before spec_bookkeeping_runner_ so destruction joins
    // async bookkeeping (which may release streams into BlockTreeStorer) first.
    struct GdnCommitSyncState;
    std::shared_ptr<GdnCommitSyncState> gdn_commit_sync_state_;
    uint64_t                            gdn_pre_offload_hook_id_ = 0;

    // Bookkeeping worker for stream-async decode dispatch. It owns a CUDA
    // stream + thread and runs D2H/specUpdate/KV release off the main thread.
    AsyncRunner spec_bookkeeping_runner_;

    torch::Stream             dspark_cache_store_sync_stream_;
    torch::Tensor             dspark_cache_store_status_;
    std::function<bool(bool)> dspark_cache_store_status_reducer_for_test_;

    // Test seam for the host transaction control transport.
    std::function<bool(bool)> speculative_target_status_reducer_for_test_;
    DeferredGdnCommitHook     deferred_gdn_commit_hook_for_test_;
    bool                      deferred_linear_scratch_enabled_ = false;
    std::function<void()>     before_model_forward_;
    std::function<void()>     after_model_forward_;
    bool                      profile_work_started_                  = false;
    bool                      has_custom_samplers_for_test_          = false;
    bool                      has_custom_fast_topk_sampler_for_test_ = false;
    bool                      draft_distributed_argmax_enabled_      = true;
    bool                      opt_post_reject_broadcast_enabled_     = true;
};
}  // namespace rtp_llm
