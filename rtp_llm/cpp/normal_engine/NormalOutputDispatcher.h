#pragma once

#include <memory>
#include <optional>

#include <torch/all.h>
#include <utility>
#include <vector>
#include "absl/status/status.h"
#include "autil/LockFreeThreadPool.h"
#include "rtp_llm/cpp/engine_base/stream/GenerateTypes.h"
#include "rtp_llm/cpp/engine_base/stream/StreamGroups.h"
#include "rtp_llm/cpp/models/SampleInfos.h"

namespace rtp_llm {

std::optional<PromptLogitsOutput> makePromptLogitsOutput(const torch::Tensor& request_logits,
                                                         const torch::Tensor& request_tokens,
                                                         int                  top_k,
                                                         int                  start,
                                                         int                  end,
                                                         bool                 return_target_logprob,
                                                         bool                 batch_invariant = false);

std::optional<ErrorInfo> collectStreamSamplerError(const std::vector<std::optional<ErrorInfo>>& processor_errors,
                                                   const torch::Tensor&                         success_cpu,
                                                   int                                          batch_idx_in,
                                                   int                                          cur_batch_size);

class NormalOutputDispatcher {
public:
    explicit NormalOutputDispatcher(std::vector<int64_t> output_vocab_ids   = {},
                                    int                  async_worker_count = 0,
                                    bool                 batch_invariant    = false);
    ~NormalOutputDispatcher();

    absl::Status dispatch(const StreamGroups& stream_groups, const MergedOutput& merge_outputs) const;

private:
    bool restoreCurrentTokenIds(const GenerateStreamPtr& stream,
                                torch::Tensor&           batch_token_ids,
                                torch::Tensor&           current_token_ids,
                                size_t                   token_position) const;

    void dispatchSingleStream(GenerateStreamPtr    stream,
                              const MergedOutput&  merge_outputs,
                              int                  batch_idx_in,
                              int                  batch_idx_out,
                              int                  token_offset,
                              bool                 return_all_probs,
                              const torch::Tensor& new_tokens_all,
                              const torch::Tensor& token_ids_cpu,
                              const torch::Tensor& success_cpu,
                              const torch::Tensor& selected_probs_cpu,
                              const torch::Tensor& selected_logprobs_cpu,
                              const torch::Tensor& custom_output_cpu,
                              int                  custom_output_batch_idx) const;

private:
    std::vector<int64_t>                       output_vocab_ids_;
    bool                                       batch_invariant_ = false;
    std::unique_ptr<autil::LockFreeThreadPool> thread_pool_;
};

}  // namespace rtp_llm
