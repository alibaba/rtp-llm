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

namespace rtp_llm {

class PyWrappedModel;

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

    absl::Status process(const ScheduleOutput& schedule_output, int64_t schedule_time_us = 0) override;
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
                                                       int                    vocab_size,
                                                       bool                   is_dspark = false);
    static bool              mustWaitBeforeStreamPreparation(bool stream_async,
                                                             bool drop_broad_sync,
                                                             bool linear_attention,
                                                             bool cache_snapshot_ready = false);
    static int               selectMtpPreviousSeqLenUpperBound(bool pending, int previous_next_bound, int host_seq_len);

    static bool              hasLinearCacheSnapshotCapacity(const std::list<GenerateStreamPtr>& streams,
                                                            const CacheConfig&                  cache_config,
                                                            const std::vector<CacheGroupType>&  group_types,
                                                            int64_t                             physical_width,
                                                            int64_t                             kernel_width,
                                                            int64_t                             max_accept_length);

    static bool isAllGreedySpeculativeBatch(const std::list<GenerateStreamPtr>& streams,
                                            const GptModelInputs&               model_input,
                                            bool                                warm_up,
                                            bool                                spec_logits_processor_present,
                                            bool                                is_tp_rank0);

    struct TargetVerifySamplingHint {
        bool compute_lm_head           = false;
        bool return_sampled_tokens     = false;
        bool require_all_hidden_states = false;
    };

    static TargetVerifySamplingHint computeTargetVerifySamplingHint(bool supports_device_lm_head,
                                                                    bool supports_device_sampling,
                                                                    bool all_greedy_spec_batch,
                                                                    bool will_use_fused_draft_tail);

    static speculative::SpeculativeSamplerOutput verifyGreedySpeculativeTokens(
        const std::list<GenerateStreamPtr>& streams,
        const torch::Tensor&                draft_tokens_2d,
        const torch::Tensor&                target_tokens_1d,
        size_t                              propose_step);

    struct PendingProposalEntry {
        std::weak_ptr<GenerateStream> stream;
        torch::Tensor                 tokens;
    };

    static torch::Tensor resolveFusedHeadProposals(
        std::unordered_map<int64_t, PendingProposalEntry>& pending_proposals,
        const std::list<GenerateStreamPtr>&                streams,
        const torch::Tensor&                               d0_cpu,
        const torch::Tensor&                               last_hidden_states,
        const torch::Tensor&                               kv_cache_kernel_block_id,
        const std::vector<std::string>&                    kv_cache_group_tags,
        const torch::Tensor&                               pre_verify_draft_kv_lens,
        size_t                                             propose_step,
        PyWrappedModel*                                    py_draft_head);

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
    absl::Status
    prepareAndCommitSpeculativeTargetState(torch::Tensor& accept_len, size_t batch_size, bool is_fake_stream = false);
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
    std::shared_ptr<RecordedBatch> buildSpVerifyRecord(int64_t record_id, const StreamGroups& groups) const;

    // decodeStep helpers — extracted to keep decodeStep readable. Each helper
    // owns a single phase (prepare, forward, broadcast, dispatch) and
    // preserves the original PROFILE_SCOPE labels.
    void           waitPreviousBookkeepingBeforeStreamPreparation(const std::list<GenerateStreamPtr>& streams);
    GptModelInputs prepareTargetVerifyInputForAsyncPrepare(const GptModelInputs& model_input, size_t batch_size);
    void           launchTargetVerifyPrepareAsync(const GptModelInputs& model_input, size_t batch_size);
    // post_rejection=true forks with the final post-commit input, which is
    // safe under speculative target hooks; the default pre-rejection fork
    // keeps its historical useAsyncPrepare() gate.
    void            launchDraftPrefillPrepareAsync(const GptModelInputs& model_input, bool post_rejection = false);
    GptModelOutputs runTargetVerifyForward(GptModelInputs& model_input, const StreamGroups& stream_groups);
    void            debugCheckLinearBlockMapAtKernelRead(const GptModelInputs& model_input,
                                                         const StreamGroups&   stream_groups) const;
    void            broadcastPostRejectionInputs(GptModelInputs& model_input);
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
    SpecLogitsVerifyRunner::LaunchResult
         buildSpecLogitsVerifyInline(const std::list<GenerateStreamPtr>& streams,
                                     const torch::Tensor&                draft_tokens,
                                     std::shared_ptr<torch::Event>       draft_tokens_ready_event);
    void collectDecodeMetrics(const StreamGroups&                          stream_groups,
                              torch::Event&                                accept_len_ready_event,
                              const speculative::SpeculativeSamplerOutput& speculative_sampler_output,
                              MtpMetricsCollector&                         metrics_collector,
                              int64_t                                      model_forward_us);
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
                                      const torch::Tensor&                         verify_position_ids,
                                      const torch::Tensor&                         kv_cache_block_id,
                                      const torch::Tensor&                         kv_cache_kernel_block_id,
                                      GptModelOutputs                              draft_prefill_model_output,
                                      SamplerOutput                                draft_prefill_sampler_output,
                                      const std::optional<LinearReplayInputs>&     linear_replay,
                                      const std::vector<GenerateStream::LinearReplayRound>& replay_rounds,
                                      std::shared_ptr<torch::Event>                rejection_event,
                                      std::shared_ptr<torch::Event>                draft_event,
                                      std::shared_ptr<RecordedBatch>               recorded_batch,
                                      MtpTargetLogprobs                            target_logprobs);

    torch::Tensor gatherPreviousTargetTokens(const StreamGroups& stream_groups,
                                             int64_t             batch_size,
                                             bool                use_device_state,
                                             bool&               from_device_state);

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
                                                   std::vector<int32_t> row_priorities);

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
                                    const torch::Tensor&                                  accept_lengths);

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
                                     MtpTargetLogprobs                            target_logprobs);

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

    void releaseAllModelBuffers();

private:
    static torch::Tensor snapshotMutableHostInputToCuda(const torch::Tensor& tensor, TensorHolder& holder);

    static bool canEarlyReturnTargetOnlyPrefill(int64_t dp_size);
    static bool shouldSkipEmptyDecode(bool streams_empty);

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
    std::shared_ptr<ExpertBalancer>                                                            expert_balancer_;
    size_t                                                                                     vocab_size_;

    // for mtp
    DataType data_type_;
    size_t   mtp_input_hidden_size_;
    size_t   propose_step_;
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

    AsyncRunner target_verify_prepare_runner_;
    AsyncRunner draft_prefill_prepare_runner_;
    // True between the post-rejection prepare fork and runDraftPrefillForward:
    // the forked worker already prepared the final input, so the hooks-mode
    // synchronous rebuild inside the forward is skipped for that call only.
    bool draft_prefill_prepare_forked_ = false;
    // Declare the worker after its target so destruction joins the worker first.
    std::unique_ptr<SpecLogitsVerifyRunner> spec_logits_verify_runner_;
    AsyncRunner                             spec_logits_verify_async_runner_;

    // Bookkeeping worker for stream-async decode dispatch. It owns a CUDA
    // stream + thread and runs D2H/specUpdate/KV release off the main thread.
    AsyncRunner spec_bookkeeping_runner_;

    torch::Stream             dspark_cache_store_sync_stream_;
    torch::Tensor             dspark_cache_store_status_;
    std::function<bool(bool)> dspark_cache_store_status_reducer_for_test_;

    // Test seam for the host transaction control transport.
    std::function<bool(bool)> speculative_target_status_reducer_for_test_;
    std::function<void()>     before_model_forward_;
    std::function<void()>     after_model_forward_;
    bool                      profile_work_started_ = false;

    std::unordered_map<int64_t, PendingProposalEntry> pending_proposals_by_stream_id_;
};
}  // namespace rtp_llm
